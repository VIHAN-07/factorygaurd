"""Repository layer for idempotent database persistence and parameterised reads."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from sqlalchemy import Engine, delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from src.database.connection import session_scope
from src.database.models import (
    DataQualityIssueRecord,
    FactAnomalyScore,
    FactMachineObservation,
    FactPrediction,
    ModelRegistryRecord,
    PipelineRun,
)
from src.ingestion.ingest import utc_now_naive
from src.logging_config import get_logger
from src.processing.validate import QualityIssue

LOGGER = get_logger("database.repository")


def _to_optional_int(value: Any) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _to_optional_float(value: Any) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    return float(value)


class FactoryGuardRepository:
    """Data-access facade encapsulating transactions and idempotent upserts."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
        )

    def create_pipeline_run(
        self,
        run_id: str,
        source: str,
        started_at: datetime,
        mode: str = "incremental",
        is_simulated: bool = False,
    ) -> None:
        """Insert a new RUNNING pipeline execution record."""
        with session_scope(self.session_factory) as session:
            session.add(
                PipelineRun(
                    run_id=run_id,
                    source=source,
                    is_simulated=is_simulated,
                    mode=mode,
                    started_at=started_at,
                    status="RUNNING",
                )
            )

    def finalize_pipeline_run(
        self,
        run_id: str,
        status: str,
        completed_at: datetime,
        records_received: int,
        records_valid: int,
        records_inserted: int,
        records_updated: int,
        records_rejected: int,
        quality_score: Optional[float],
        duration_ms: int,
        error_summary: Optional[str] = None,
    ) -> None:
        """Update execution metrics and final status for a pipeline run."""
        with session_scope(self.session_factory) as session:
            run = session.get(PipelineRun, run_id)
            if run is None:
                raise LookupError(f"PipelineRun '{run_id}' does not exist.")
            run.status = status
            run.completed_at = completed_at
            run.records_received = records_received
            run.records_valid = records_valid
            run.records_inserted = records_inserted
            run.records_updated = records_updated
            run.records_rejected = records_rejected
            run.quality_score = quality_score
            run.duration_ms = duration_ms
            run.error_summary = error_summary

    def record_quality_issues(
        self,
        issues: list[QualityIssue],
        detected_at: Optional[datetime] = None,
    ) -> int:
        """Bulk-insert validation findings for a pipeline run."""
        if not issues:
            return 0
        timestamp = detected_at or utc_now_naive()
        records = [
            DataQualityIssueRecord(
                run_id=issue.run_id,
                record_identifier=issue.record_identifier,
                source_row_number=issue.source_row_number,
                column_name=issue.column_name,
                issue_category=issue.issue_category,
                severity=issue.severity.value,
                description=issue.description[:512],
                observed_value=issue.observed_value[:128] if issue.observed_value else None,
                detected_at=timestamp,
            )
            for issue in issues
        ]
        with session_scope(self.session_factory) as session:
            session.bulk_save_objects(records)
        return len(records)

    def upsert_observations(
        self,
        df: pd.DataFrame,
        batch_id: str,
        mode: str = "incremental",
        is_simulated: bool = False,
        ingested_at: Optional[datetime] = None,
    ) -> tuple[int, int]:
        """Idempotently load validated observations keyed on unique ``udi``.

        - ``incremental``: insert unseen UDIs only; skip existing UDIs without
          creating duplicates (returns ``(inserted, 0)``).
        - ``full_refresh``: update existing rows matching ``udi`` in place
          while preserving ``observation_id`` foreign keys, and insert new rows
          (returns ``(inserted, updated)``).
        """
        if df.empty:
            return 0, 0
        if mode not in ("incremental", "full_refresh"):
            raise ValueError(f"Unsupported load mode '{mode}'. Use 'incremental' or 'full_refresh'.")

        ts = ingested_at or utc_now_naive()
        udis = [int(u) for u in df["udi"].tolist()]
        inserted = 0
        updated = 0

        with session_scope(self.session_factory) as session:
            existing_by_udi: dict[int, FactMachineObservation] = {}
            chunk_size = 500
            for start in range(0, len(udis), chunk_size):
                chunk = udis[start : start + chunk_size]
                stmt = select(FactMachineObservation).where(FactMachineObservation.udi.in_(chunk))
                for obs in session.scalars(stmt):
                    existing_by_udi[obs.udi] = obs

            new_objects: list[FactMachineObservation] = []
            for row in df.to_dict(orient="records"):
                udi = int(row["udi"])
                existing = existing_by_udi.get(udi)
                if existing is not None:
                    if mode == "full_refresh":
                        existing.product_id = str(row["product_id"])
                        existing.product_type = str(row["product_type"])
                        existing.air_temperature_k = float(row["air_temperature_k"])
                        existing.process_temperature_k = float(row["process_temperature_k"])
                        existing.rotational_speed_rpm = float(row["rotational_speed_rpm"])
                        existing.torque_nm = float(row["torque_nm"])
                        existing.tool_wear_min = float(row["tool_wear_min"])
                        existing.temp_diff_k = _to_optional_float(row.get("temp_diff_k"))
                        existing.mechanical_power_w = _to_optional_float(
                            row.get("mechanical_power_w")
                        )
                        existing.actual_failure = _to_optional_int(row.get("actual_failure"))
                        existing.failure_type = (
                            str(row["failure_type"])
                            if row.get("failure_type") is not None
                            and not pd.isna(row.get("failure_type"))
                            else None
                        )
                        existing.batch_id = batch_id
                        existing.quality_status = str(row.get("quality_status", "VALID"))
                        existing.is_simulated = is_simulated
                        existing.ingested_at = ts
                        updated += 1
                    continue

                new_objects.append(
                    FactMachineObservation(
                        udi=udi,
                        product_id=str(row["product_id"]),
                        product_type=str(row["product_type"]),
                        air_temperature_k=float(row["air_temperature_k"]),
                        process_temperature_k=float(row["process_temperature_k"]),
                        rotational_speed_rpm=float(row["rotational_speed_rpm"]),
                        torque_nm=float(row["torque_nm"]),
                        tool_wear_min=float(row["tool_wear_min"]),
                        temp_diff_k=_to_optional_float(row.get("temp_diff_k")),
                        mechanical_power_w=_to_optional_float(row.get("mechanical_power_w")),
                        actual_failure=_to_optional_int(row.get("actual_failure")),
                        failure_type=(
                            str(row["failure_type"])
                            if row.get("failure_type") is not None
                            and not pd.isna(row.get("failure_type"))
                            else None
                        ),
                        batch_id=batch_id,
                        quality_status=str(row.get("quality_status", "VALID")),
                        is_simulated=is_simulated,
                        ingested_at=ts,
                    )
                )

            if new_objects:
                session.bulk_save_objects(new_objects)
                inserted = len(new_objects)

        LOGGER.info(
            "Database load complete batch_id=%s mode=%s inserted=%d updated=%d skipped=%d",
            batch_id,
            mode,
            inserted,
            updated,
            len(df) - inserted - updated,
        )
        return inserted, updated

    def register_model(
        self,
        model_version: str,
        model_name: str,
        algorithm: str,
        model_type: str,
        metrics: dict[str, Any],
        artifact_location: str,
        feature_version: str,
        decision_threshold: Optional[float] = None,
        training_timestamp: Optional[datetime] = None,
        is_active: bool = True,
        notes: Optional[str] = None,
    ) -> None:
        """Register or update a trained model version and optionally mark it active."""
        ts = training_timestamp or utc_now_naive()
        with session_scope(self.session_factory) as session:
            if is_active:
                session.execute(
                    update(ModelRegistryRecord)
                    .where(ModelRegistryRecord.model_type == model_type)
                    .values(is_active=False)
                )
            existing = session.get(ModelRegistryRecord, model_version)
            serialized_metrics = json.dumps(metrics, indent=2, default=str)
            if existing is None:
                session.add(
                    ModelRegistryRecord(
                        model_version=model_version,
                        model_name=model_name,
                        algorithm=algorithm,
                        model_type=model_type,
                        is_active=is_active,
                        training_timestamp=ts,
                        decision_threshold=decision_threshold,
                        metrics_json=serialized_metrics,
                        artifact_location=artifact_location,
                        feature_version=feature_version,
                        notes=notes,
                    )
                )
            else:
                existing.model_name = model_name
                existing.algorithm = algorithm
                existing.model_type = model_type
                existing.is_active = is_active
                existing.training_timestamp = ts
                existing.decision_threshold = decision_threshold
                existing.metrics_json = serialized_metrics
                existing.artifact_location = artifact_location
                existing.feature_version = feature_version
                existing.notes = notes

    def upsert_predictions(self, predictions: list[dict[str, Any]]) -> int:
        """Idempotently persist supervised predictions keyed on (observation_id, model_version)."""
        if not predictions:
            return 0
        now = utc_now_naive()
        with session_scope(self.session_factory) as session:
            model_versions = {str(p["model_version"]) for p in predictions}
            obs_ids = [int(p["observation_id"]) for p in predictions]
            existing_map: dict[tuple[int, str], FactPrediction] = {}

            chunk_size = 500
            for start in range(0, len(obs_ids), chunk_size):
                chunk = obs_ids[start : start + chunk_size]
                stmt = select(FactPrediction).where(
                    FactPrediction.observation_id.in_(chunk),
                    FactPrediction.model_version.in_(model_versions),
                )
                for rec in session.scalars(stmt):
                    existing_map[(rec.observation_id, rec.model_version)] = rec

            new_rows: list[FactPrediction] = []
            for pred in predictions:
                key = (int(pred["observation_id"]), str(pred["model_version"]))
                ts = pred.get("prediction_timestamp", now)
                if key in existing_map:
                    row = existing_map[key]
                    row.predicted_failure = int(pred["predicted_failure"])
                    row.failure_probability = float(pred["failure_probability"])
                    row.risk_category = str(pred["risk_category"])
                    row.decision_threshold = float(pred["decision_threshold"])
                    row.prediction_timestamp = ts
                else:
                    new_rows.append(
                        FactPrediction(
                            observation_id=key[0],
                            model_version=key[1],
                            predicted_failure=int(pred["predicted_failure"]),
                            failure_probability=float(pred["failure_probability"]),
                            risk_category=str(pred["risk_category"]),
                            decision_threshold=float(pred["decision_threshold"]),
                            prediction_timestamp=ts,
                        )
                    )
            if new_rows:
                session.bulk_save_objects(new_rows)
        return len(predictions)

    def upsert_anomaly_scores(self, scores: list[dict[str, Any]]) -> int:
        """Idempotently persist Isolation Forest anomaly scores."""
        if not scores:
            return 0
        now = utc_now_naive()
        with session_scope(self.session_factory) as session:
            model_versions = {str(s["model_version"]) for s in scores}
            obs_ids = [int(s["observation_id"]) for s in scores]
            existing_map: dict[tuple[int, str], FactAnomalyScore] = {}

            chunk_size = 500
            for start in range(0, len(obs_ids), chunk_size):
                chunk = obs_ids[start : start + chunk_size]
                stmt = select(FactAnomalyScore).where(
                    FactAnomalyScore.observation_id.in_(chunk),
                    FactAnomalyScore.model_version.in_(model_versions),
                )
                for rec in session.scalars(stmt):
                    existing_map[(rec.observation_id, rec.model_version)] = rec

            new_rows: list[FactAnomalyScore] = []
            for item in scores:
                key = (int(item["observation_id"]), str(item["model_version"]))
                ts = item.get("scored_at", now)
                if key in existing_map:
                    row = existing_map[key]
                    row.is_anomaly = int(item["is_anomaly"])
                    row.anomaly_score = float(item["anomaly_score"])
                    row.normalized_anomaly_risk = float(item["normalized_anomaly_risk"])
                    row.scored_at = ts
                else:
                    new_rows.append(
                        FactAnomalyScore(
                            observation_id=key[0],
                            model_version=key[1],
                            is_anomaly=int(item["is_anomaly"]),
                            anomaly_score=float(item["anomaly_score"]),
                            normalized_anomaly_risk=float(item["normalized_anomaly_risk"]),
                            scored_at=ts,
                        )
                    )
            if new_rows:
                session.bulk_save_objects(new_rows)
        return len(scores)

    def fetch_observations_df(self, include_simulated: bool = True) -> pd.DataFrame:
        """Read observations from ``fact_machine_observations`` into a DataFrame."""
        stmt = select(FactMachineObservation).order_by(FactMachineObservation.udi.asc())
        if not include_simulated:
            stmt = stmt.where(FactMachineObservation.is_simulated.is_(False))
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def count_observations(self) -> int:
        with session_scope(self.session_factory) as session:
            return int(session.scalar(select(func.count(FactMachineObservation.observation_id))) or 0)

    def fetch_pipeline_runs_df(self) -> pd.DataFrame:
        stmt = select(PipelineRun).order_by(PipelineRun.started_at.desc())
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def fetch_quality_issues_df(
        self,
        run_id: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        stmt = select(DataQualityIssueRecord).order_by(DataQualityIssueRecord.detected_at.desc())
        if run_id:
            stmt = stmt.where(DataQualityIssueRecord.run_id == run_id)
        if severity:
            stmt = stmt.where(DataQualityIssueRecord.severity == severity)
        stmt = stmt.limit(limit)
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def fetch_model_registry_df(self) -> pd.DataFrame:
        stmt = select(ModelRegistryRecord).order_by(ModelRegistryRecord.training_timestamp.desc())
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def clear_predictions_for_model(self, model_version: str) -> None:
        with session_scope(self.session_factory) as session:
            session.execute(
                delete(FactPrediction).where(FactPrediction.model_version == model_version)
            )
