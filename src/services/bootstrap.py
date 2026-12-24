"""Idempotent cold-start bootstrap helper for empty SQLite cloud deployments.

When FactoryGuard is deployed to Streamlit Community Cloud from GitHub,
``data/factoryguard.db`` and ``data/raw/ai4i2020.csv`` are excluded by
``.gitignore``. This module populates an empty SQLite database on first boot
using the official UCI AI4I 2020 dataset, the committed model artifacts, and
the clearly labelled simulated demo batch so all 5 dashboard pages work live.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

from sqlalchemy import Engine

from src.config import FEATURE_VERSION, AppConfig, load_config
from src.database import FactoryGuardRepository, init_database_schema
from src.logging_config import get_logger
from src.ml.anomaly import (
    ANOMALY_ARTIFACT_FILENAME,
    ANOMALY_METADATA_FILENAME,
    load_anomaly_bundle,
)
from src.ml.evaluate import EVAL_REPORT_JSON
from src.ml.train import BEST_MODEL_FILENAME, TRAINING_SUMMARY_FILENAME
from src.pipeline import run_pipeline

LOGGER = get_logger("services.bootstrap")
_BOOTSTRAP_LOCK = threading.Lock()


def _ensure_official_dataset(raw_path: Path) -> Path:
    """Download the official UCI AI4I 2020 dataset if not present locally."""
    if raw_path.exists() and raw_path.stat().st_size > 10_000:
        return raw_path

    from scripts.download_data import download_via_https_fallback, download_via_ucimlrepo

    try:
        download_via_ucimlrepo(raw_path)
        return raw_path
    except Exception as exc:
        LOGGER.warning("ucimlrepo fetch failed during bootstrap (%s); trying HTTPS fallback.", exc)

    download_via_https_fallback(raw_path)
    return raw_path


def _register_committed_models(repo: FactoryGuardRepository, cfg: AppConfig) -> None:
    """Ensure committed classifier and anomaly artifacts exist in ``model_registry``."""
    clf_path = cfg.paths.models_dir / BEST_MODEL_FILENAME
    training_summary_path = cfg.paths.models_dir / TRAINING_SUMMARY_FILENAME
    eval_report_path = cfg.paths.ml_reports_dir / EVAL_REPORT_JSON

    if clf_path.exists():
        try:
            import joblib

            bundle = joblib.load(clf_path)
            metrics = (
                json.loads(training_summary_path.read_text(encoding="utf-8"))
                if training_summary_path.exists()
                else {}
            )
            if eval_report_path.exists():
                eval_data = json.loads(eval_report_path.read_text(encoding="utf-8"))
                sel = eval_data.get("selected_model", {})
                metrics["held_out_test_evaluation"] = {
                    "metrics": sel.get("test_metrics_at_tuned_threshold", {}),
                    "confusion_matrix": sel.get("confusion_matrix", {}),
                    "bootstrap_95_ci": sel.get("bootstrap_95_ci", {}),
                }
            repo.register_model(
                model_version=str(bundle["model_version"]),
                model_name=str(bundle.get("model_name", "random_forest_standard")),
                algorithm=str(bundle.get("algorithm", "RandomForestClassifier")),
                model_type="classification",
                metrics=metrics,
                artifact_location=f"models/{BEST_MODEL_FILENAME}",
                feature_version=str(bundle.get("feature_version", FEATURE_VERSION)),
                decision_threshold=float(bundle["decision_threshold"]),
                is_active=True,
                notes="Pre-trained artifact registered on cold-start bootstrap.",
            )
            LOGGER.info("Registered classifier '%s' for bootstrap.", bundle["model_version"])
        except Exception as exc:
            LOGGER.warning("Skipping classifier registration during bootstrap: %s", exc)

    anom_path = cfg.paths.models_dir / ANOMALY_ARTIFACT_FILENAME
    anom_meta_path = cfg.paths.models_dir / ANOMALY_METADATA_FILENAME
    if anom_path.exists():
        try:
            bundle = load_anomaly_bundle(anom_path)
            meta = (
                json.loads(anom_meta_path.read_text(encoding="utf-8"))
                if anom_meta_path.exists()
                else {}
            )
            repo.register_model(
                model_version=str(bundle["model_version"]),
                model_name=str(meta.get("model_name", "FactoryGuard Isolation Forest Anomaly Detector")),
                algorithm=str(bundle.get("algorithm", "IsolationForest")),
                model_type="anomaly_detection",
                metrics=meta,
                artifact_location=f"models/{ANOMALY_ARTIFACT_FILENAME}",
                feature_version=str(bundle.get("feature_version", FEATURE_VERSION)),
                decision_threshold=float(bundle.get("contamination", cfg.ml.anomaly_contamination)),
                is_active=True,
                notes="Unsupervised Isolation Forest registered on cold-start bootstrap.",
            )
            LOGGER.info("Registered anomaly detector '%s' for bootstrap.", bundle["model_version"])
        except Exception as exc:
            LOGGER.warning("Skipping anomaly detector registration during bootstrap: %s", exc)


def bootstrap_sqlite_if_empty(
    engine: Engine,
    config: Optional[AppConfig] = None,
) -> bool:
    """Populate an empty SQLite database once with official + simulated demo data.

    Returns ``True`` if bootstrapping executed, ``False`` if skipped (already
    populated or non-SQLite database).
    """
    if engine.dialect.name != "sqlite":
        return False

    cfg = config or load_config()
    with _BOOTSTRAP_LOCK:
        init_database_schema(engine)
        repo = FactoryGuardRepository(engine)
        if repo.count_observations() > 0:
            return False

        LOGGER.info("Empty SQLite database detected — starting one-time FactoryGuard bootstrap...")
        cfg.paths.ensure_directories()
        db_url = str(engine.url)

        raw_csv = _ensure_official_dataset(cfg.paths.raw_dataset_path)
        _register_committed_models(repo, cfg)

        run_pipeline(
            source_path=raw_csv,
            mode="incremental",
            config=cfg,
            database_url=db_url,
            is_simulated=False,
            score_models=True,
        )

        # Also ingest the clearly-labelled simulated batch so Data Quality quarantine works out of the box.
        from scripts.create_demo_batch import build_simulated_batch

        demo_csv = cfg.paths.raw_dir / "simulated_demo_batch.csv"
        if not demo_csv.exists():
            build_simulated_batch(start_udi=20001, seed=cfg.ml.random_seed).to_csv(
                demo_csv, index=False
            )
        run_pipeline(
            source_path=demo_csv,
            mode="incremental",
            config=cfg,
            database_url=db_url,
            is_simulated=True,
            score_models=True,
        )
        LOGGER.info("One-time cold-start bootstrap completed successfully.")
        return True
