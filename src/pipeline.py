"""End-to-end ETL pipeline orchestrator for FactoryGuard.

Connects:
    CSV Ingestion -> Schema & Data-Quality Validation -> Quarantine ->
    Cleaning -> Feature Engineering -> Processed Snapshot -> Database Load ->
    (Optional) Prediction & Anomaly Scoring when trained models exist.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config
from src.database import (
    FactoryGuardRepository,
    create_db_engine,
    init_database_schema,
)
from src.ingestion.ingest import IngestionError, generate_run_id, ingest_csv, utc_now_naive
from src.logging_config import get_logger, setup_logging
from src.ml.anomaly import ANOMALY_ARTIFACT_FILENAME, score_and_persist_anomalies
from src.ml.predict import PredictionService
from src.ml.train import BEST_MODEL_FILENAME
from src.processing.clean import clean_observations
from src.processing.features import engineer_features
from src.processing.quality_report import save_quality_report
from src.processing.validate import validate_dataframe, write_quarantine_artifacts

LOGGER = get_logger("pipeline")


@dataclass
class PipelineRunSummary:
    """Structured result returned by :func:`run_pipeline`."""

    run_id: str
    source: str
    status: str
    records_received: int
    records_valid: int
    records_inserted: int
    records_updated: int
    records_rejected: int
    quality_score: float
    duration_ms: int
    quarantine_csv: Optional[Path]
    quality_report_json: Optional[Path]
    processed_csv: Optional[Path]
    predictions_scored: int
    anomalies_scored: int
    error_summary: Optional[str] = None


def run_pipeline(
    source_path: Optional[Path] = None,
    mode: str = "incremental",
    config: Optional[AppConfig] = None,
    database_url: Optional[str] = None,
    is_simulated: Optional[bool] = None,
    score_models: bool = True,
) -> PipelineRunSummary:
    """Execute one complete, auditable ETL pipeline run."""
    cfg = config or load_config()
    csv_path = Path(source_path) if source_path is not None else cfg.paths.raw_dataset_path
    if mode not in ("incremental", "full_refresh"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'incremental' or 'full_refresh'.")

    run_id = generate_run_id()
    started_at = utc_now_naive()
    source_label = csv_path.name
    inferred_sim = (
        is_simulated
        if is_simulated is not None
        else any(tok in source_label.lower() for tok in ("demo", "simulated", "synthetic_batch"))
    )

    engine = create_db_engine(cfg.database, database_url=database_url)
    init_database_schema(engine)
    repo = FactoryGuardRepository(engine)
    repo.create_pipeline_run(
        run_id=run_id,
        source=source_label,
        started_at=started_at,
        mode=mode,
        is_simulated=inferred_sim,
    )

    records_received = 0
    records_valid = 0
    records_inserted = 0
    records_updated = 0
    records_rejected = 0
    quality_score: float = 0.0
    quarantine_csv: Optional[Path] = None
    quality_report_json: Optional[Path] = None
    processed_csv: Optional[Path] = None
    predictions_scored = 0
    anomalies_scored = 0

    try:
        # 1. Ingest CSV
        ingestion = ingest_csv(
            csv_path=csv_path,
            run_id=run_id,
            source_label=source_label,
            is_simulated=inferred_sim,
        )
        records_received = ingestion.records_received

        # 2. Validate & Quarantine
        validation = validate_dataframe(
            ingestion.dataframe,
            run_id=run_id,
            rules=cfg.validation,
            require_target=False,
        )
        quality_score = validation.quality_score
        records_valid = validation.records_valid
        records_rejected = validation.records_rejected

        quarantine_csv, _ = write_quarantine_artifacts(validation, cfg.paths.quarantine_dir)
        quality_report_json, _ = save_quality_report(
            validation,
            cfg.paths.quality_reports_dir,
            source=source_label,
            is_simulated=inferred_sim,
        )
        repo.record_quality_issues(validation.issues, detected_at=utc_now_naive())

        if not validation.schema_valid:
            err_msg = (
                f"Schema validation failed for '{source_label}': "
                f"missing required columns {ingestion.missing_required_columns}."
            )
            completed_at = utc_now_naive()
            duration_ms = max(0, int((completed_at - started_at).total_seconds() * 1000))
            repo.finalize_pipeline_run(
                run_id=run_id,
                status="FAILED",
                completed_at=completed_at,
                records_received=records_received,
                records_valid=0,
                records_inserted=0,
                records_updated=0,
                records_rejected=records_rejected,
                quality_score=0.0,
                duration_ms=duration_ms,
                error_summary=err_msg,
            )
            return PipelineRunSummary(
                run_id=run_id,
                source=source_label,
                status="FAILED",
                records_received=records_received,
                records_valid=0,
                records_inserted=0,
                records_updated=0,
                records_rejected=records_rejected,
                quality_score=0.0,
                duration_ms=duration_ms,
                quarantine_csv=quarantine_csv,
                quality_report_json=quality_report_json,
                processed_csv=None,
                predictions_scored=0,
                anomalies_scored=0,
                error_summary=err_msg,
            )

        # 3. Clean & Engineer Features
        cleaned_df = clean_observations(validation.valid_df)
        featured_df = engineer_features(cleaned_df) if not cleaned_df.empty else cleaned_df

        if not featured_df.empty:
            processed_csv = cfg.paths.processed_dir / f"processed_{run_id}.csv"
            featured_df.to_csv(processed_csv, index=False)
            latest_processed = cfg.paths.processed_dir / "latest_processed.csv"
            if not inferred_sim:
                featured_df.to_csv(latest_processed, index=False)

            # 4. Idempotent Database Load
            records_inserted, records_updated = repo.upsert_observations(
                featured_df,
                batch_id=run_id,
                mode=mode,
                is_simulated=inferred_sim,
                ingested_at=utc_now_naive(),
            )

        # 5. Optional automatic scoring with saved models (when available)
        if score_models and records_valid > 0:
            clf_path = cfg.paths.models_dir / BEST_MODEL_FILENAME
            if clf_path.exists():
                try:
                    service = PredictionService(artifact_path=clf_path, config=cfg)
                    predictions_scored = service.score_and_persist_observations(
                        repo, batch_id=run_id
                    )
                except Exception as exc:
                    LOGGER.warning("Automatic prediction scoring skipped: %s", exc)

            anom_path = cfg.paths.models_dir / ANOMALY_ARTIFACT_FILENAME
            if anom_path.exists():
                try:
                    anomalies_scored = score_and_persist_anomalies(repo, anom_path)
                except Exception as exc:
                    LOGGER.warning("Automatic anomaly scoring skipped: %s", exc)

        status = "PARTIAL_SUCCESS" if records_rejected > 0 and records_valid > 0 else "SUCCESS"
        if records_received > 0 and records_valid == 0:
            status = "FAILED"

        completed_at = utc_now_naive()
        duration_ms = max(0, int((completed_at - started_at).total_seconds() * 1000))
        repo.finalize_pipeline_run(
            run_id=run_id,
            status=status,
            completed_at=completed_at,
            records_received=records_received,
            records_valid=records_valid,
            records_inserted=records_inserted,
            records_updated=records_updated,
            records_rejected=records_rejected,
            quality_score=quality_score,
            duration_ms=duration_ms,
            error_summary=None,
        )
        LOGGER.info(
            "Pipeline run %s finished status=%s received=%d valid=%d inserted=%d "
            "updated=%d rejected=%d score=%.2f duration_ms=%d",
            run_id,
            status,
            records_received,
            records_valid,
            records_inserted,
            records_updated,
            records_rejected,
            quality_score,
            duration_ms,
        )
        return PipelineRunSummary(
            run_id=run_id,
            source=source_label,
            status=status,
            records_received=records_received,
            records_valid=records_valid,
            records_inserted=records_inserted,
            records_updated=records_updated,
            records_rejected=records_rejected,
            quality_score=quality_score,
            duration_ms=duration_ms,
            quarantine_csv=quarantine_csv,
            quality_report_json=quality_report_json,
            processed_csv=processed_csv,
            predictions_scored=predictions_scored,
            anomalies_scored=anomalies_scored,
        )

    except (FileNotFoundError, IngestionError, Exception) as exc:
        completed_at = utc_now_naive()
        duration_ms = max(0, int((completed_at - started_at).total_seconds() * 1000))
        error_text = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("Pipeline run %s failed: %s", run_id, error_text)
        repo.finalize_pipeline_run(
            run_id=run_id,
            status="FAILED",
            completed_at=completed_at,
            records_received=records_received,
            records_valid=records_valid,
            records_inserted=records_inserted,
            records_updated=records_updated,
            records_rejected=records_rejected,
            quality_score=quality_score if quality_score > 0 else None,
            duration_ms=duration_ms,
            error_summary=error_text,
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FactoryGuard ETL pipeline.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Path to input CSV file (defaults to data/raw/ai4i2020.csv).",
    )
    parser.add_argument(
        "--mode",
        choices=("incremental", "full_refresh"),
        default="incremental",
        help="Database load mode: insert unseen UDIs only ('incremental') or update existing rows ('full_refresh').",
    )
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="Explicitly flag input batch as simulated demo data.",
    )
    parser.add_argument(
        "--skip-scoring",
        action="store_true",
        help="Skip automatic ML prediction and anomaly scoring after loading.",
    )
    return parser.parse_args()


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)
    args = parse_args()

    try:
        summary = run_pipeline(
            source_path=args.source,
            mode=args.mode,
            config=cfg,
            is_simulated=True if args.simulated else None,
            score_models=not args.skip_scoring,
        )
    except Exception:
        return 1

    return 0 if summary.status in ("SUCCESS", "PARTIAL_SUCCESS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
