"""Pure-Python data-access and aggregation layer powering the Streamlit dashboard.

Keeping query logic and KPI calculations outside Streamlit modules allows full
automated verification with Pytest without needing a browser or live server.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sqlalchemy import Engine, select, text

from src.config import AppConfig, load_config
from src.database.models import (
    DataQualityIssueRecord,
    FactAnomalyScore,
    FactMachineObservation,
    FactPrediction,
    ModelRegistryRecord,
    PipelineRun,
)
from src.logging_config import get_logger
from src.ml.evaluate import EVAL_REPORT_JSON
from src.ml.predict import PredictionResult, PredictionService
from src.ml.train import BEST_MODEL_FILENAME, TRAINING_SUMMARY_FILENAME

LOGGER = get_logger("services.dashboard_service")


class DashboardService:
    """Provides live database summaries, filtered views, and ML reports for the UI."""

    def __init__(self, engine: Engine, config: Optional[AppConfig] = None) -> None:
        self.engine = engine
        self.config = config or load_config()

    def get_active_models(self) -> dict[str, Optional[dict[str, Any]]]:
        """Return active classification and anomaly-detection registry entries."""
        result: dict[str, Optional[dict[str, Any]]] = {
            "classification": None,
            "anomaly_detection": None,
        }
        stmt = select(ModelRegistryRecord).where(ModelRegistryRecord.is_active.is_(True))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        for row in rows:
            item = dict(row)
            if item.get("metrics_json"):
                try:
                    item["metrics"] = json.loads(str(item["metrics_json"]))
                except json.JSONDecodeError:
                    item["metrics"] = {}
            mtype = str(item.get("model_type", ""))
            if mtype in result:
                result[mtype] = item
        return result

    def get_overview_kpis(self) -> dict[str, Any]:
        """Compute live Overview KPI metrics directly from database tables."""
        with self.engine.connect() as conn:
            obs_row = conn.execute(
                text(
                    """
                    SELECT
                        COUNT(*) AS total_observations,
                        SUM(CASE WHEN is_simulated = 1 THEN 1 ELSE 0 END) AS simulated_observations,
                        SUM(CASE WHEN actual_failure IS NOT NULL THEN 1 ELSE 0 END) AS labelled_observations,
                        SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS historical_failures
                    FROM fact_machine_observations
                    """
                )
            ).mappings().one()

            high_risk_count = conn.execute(
                text(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM fact_predictions p
                    INNER JOIN model_registry m ON p.model_version = m.model_version
                    WHERE m.is_active = 1
                      AND m.model_type = 'classification'
                      AND p.risk_category = 'High Risk'
                    """
                )
            ).scalar() or 0

            anomaly_count = conn.execute(
                text(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM fact_anomaly_scores a
                    INNER JOIN model_registry m ON a.model_version = m.model_version
                    WHERE m.is_active = 1
                      AND m.model_type = 'anomaly_detection'
                      AND a.is_anomaly = 1
                    """
                )
            ).scalar() or 0

            latest_run = conn.execute(
                text(
                    """
                    SELECT run_id, status, quality_score, started_at, records_received, records_rejected
                    FROM pipeline_runs
                    ORDER BY started_at DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()

        total_obs = int(obs_row["total_observations"] or 0)
        sim_obs = int(obs_row["simulated_observations"] or 0)
        labelled_obs = int(obs_row["labelled_observations"] or 0)
        hist_failures = int(obs_row["historical_failures"] or 0)
        failure_rate_pct = (100.0 * hist_failures / labelled_obs) if labelled_obs > 0 else 0.0

        return {
            "total_observations": total_obs,
            "simulated_observations": sim_obs,
            "has_simulated_data": sim_obs > 0,
            "labelled_observations": labelled_obs,
            "historical_failures": hist_failures,
            "historical_failure_rate_pct": round(failure_rate_pct, 2),
            "predicted_high_risk_count": int(high_risk_count),
            "anomaly_count": int(anomaly_count),
            "latest_quality_score": (
                float(latest_run["quality_score"])
                if latest_run and latest_run["quality_score"] is not None
                else None
            ),
            "latest_pipeline_status": str(latest_run["status"]) if latest_run else "NO RUNS",
            "latest_run_id": str(latest_run["run_id"]) if latest_run else None,
        }

    def get_enriched_observations_df(
        self,
        product_type: Optional[str] = None,
        risk_category: Optional[str] = None,
        anomaly_status: Optional[str] = None,
        data_origin: str = "all",
    ) -> pd.DataFrame:
        """Join observations with active classifier predictions and anomaly scores."""
        active_models = self.get_active_models()
        clf_ver = active_models["classification"]["model_version"] if active_models["classification"] else None
        anom_ver = active_models["anomaly_detection"]["model_version"] if active_models["anomaly_detection"] else None

        obs_stmt = select(
            FactMachineObservation.observation_id,
            FactMachineObservation.udi,
            FactMachineObservation.product_id,
            FactMachineObservation.product_type,
            FactMachineObservation.air_temperature_k,
            FactMachineObservation.process_temperature_k,
            FactMachineObservation.rotational_speed_rpm,
            FactMachineObservation.torque_nm,
            FactMachineObservation.tool_wear_min,
            FactMachineObservation.temp_diff_k,
            FactMachineObservation.mechanical_power_w,
            FactMachineObservation.actual_failure,
            FactMachineObservation.failure_type,
            FactMachineObservation.quality_status,
            FactMachineObservation.is_simulated,
            FactMachineObservation.batch_id,
            FactMachineObservation.ingested_at,
        )
        if product_type and product_type != "All":
            obs_stmt = obs_stmt.where(FactMachineObservation.product_type == product_type)
        if data_origin == "official":
            obs_stmt = obs_stmt.where(FactMachineObservation.is_simulated.is_(False))
        elif data_origin == "simulated":
            obs_stmt = obs_stmt.where(FactMachineObservation.is_simulated.is_(True))

        with self.engine.connect() as conn:
            obs_df = pd.read_sql_query(obs_stmt, conn)
            if obs_df.empty:
                return obs_df

            if clf_ver:
                pred_stmt = select(
                    FactPrediction.observation_id,
                    FactPrediction.predicted_failure,
                    FactPrediction.failure_probability,
                    FactPrediction.risk_category,
                    FactPrediction.model_version.label("prediction_model_version"),
                ).where(FactPrediction.model_version == clf_ver)
                pred_df = pd.read_sql_query(pred_stmt, conn)
                obs_df = obs_df.merge(pred_df, on="observation_id", how="left")
            else:
                obs_df["predicted_failure"] = pd.NA
                obs_df["failure_probability"] = pd.NA
                obs_df["risk_category"] = "Unscored"
                obs_df["prediction_model_version"] = None

            if anom_ver:
                anom_stmt = select(
                    FactAnomalyScore.observation_id,
                    FactAnomalyScore.is_anomaly,
                    FactAnomalyScore.anomaly_score,
                    FactAnomalyScore.normalized_anomaly_risk,
                ).where(FactAnomalyScore.model_version == anom_ver)
                anom_df = pd.read_sql_query(anom_stmt, conn)
                obs_df = obs_df.merge(anom_df, on="observation_id", how="left")
            else:
                obs_df["is_anomaly"] = pd.NA
                obs_df["anomaly_score"] = pd.NA
                obs_df["normalized_anomaly_risk"] = pd.NA

        obs_df["risk_category"] = obs_df["risk_category"].fillna("Unscored")
        obs_df["anomaly_label"] = obs_df["is_anomaly"].map(
            lambda x: "Unscored" if pd.isna(x) else ("Anomaly" if int(x) == 1 else "Normal")
        )

        if risk_category and risk_category != "All":
            obs_df = obs_df.loc[obs_df["risk_category"] == risk_category]
        if anomaly_status and anomaly_status != "All":
            obs_df = obs_df.loc[obs_df["anomaly_label"] == anomaly_status]

        return obs_df.sort_values(
            by=["failure_probability", "udi"], ascending=[False, True], na_position="last"
        ).reset_index(drop=True)

    def get_failures_by_product_type_df(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text(
                    """
                    SELECT
                        product_type,
                        COUNT(*) AS observations,
                        SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS failures,
                        ROUND(100.0 * SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS failure_rate_pct
                    FROM fact_machine_observations
                    WHERE actual_failure IS NOT NULL
                    GROUP BY product_type
                    ORDER BY product_type
                    """
                ),
                conn,
            )

    def get_prediction_distribution_df(self) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql_query(
                text(
                    """
                    SELECT
                        p.risk_category,
                        COUNT(*) AS observations,
                        SUM(CASE WHEN o.actual_failure = 1 THEN 1 ELSE 0 END) AS historical_failures
                    FROM fact_predictions p
                    INNER JOIN fact_machine_observations o ON p.observation_id = o.observation_id
                    INNER JOIN model_registry m ON p.model_version = m.model_version
                    WHERE m.is_active = 1 AND m.model_type = 'classification'
                    GROUP BY p.risk_category
                    """
                ),
                conn,
            )

    def get_pipeline_runs_df(self) -> pd.DataFrame:
        stmt = select(PipelineRun).order_by(PipelineRun.started_at.desc())
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def get_quality_issues_df(
        self,
        run_id: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        stmt = select(DataQualityIssueRecord).order_by(DataQualityIssueRecord.detected_at.desc())
        if run_id and run_id != "All":
            stmt = stmt.where(DataQualityIssueRecord.run_id == run_id)
        if severity and severity != "All":
            stmt = stmt.where(DataQualityIssueRecord.severity == severity)
        stmt = stmt.limit(limit)
        with self.engine.connect() as conn:
            return pd.read_sql_query(stmt, conn)

    def get_quality_reports(self) -> list[dict[str, Any]]:
        """Load per-run quality JSON summaries from `reports/data_quality/`."""
        reports_dir = self.config.paths.quality_reports_dir
        if not reports_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(reports_dir.glob("quality_run_*.json"), reverse=True):
            try:
                items.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError) as exc:
                LOGGER.warning("Skipping unreadable quality report %s: %s", path, exc)
        return items

    def get_quarantined_records_df(self, run_id: Optional[str] = None) -> pd.DataFrame:
        """Load rejected records preserved under `data/quarantine/`."""
        q_dir = self.config.paths.quarantine_dir
        if not q_dir.exists():
            return pd.DataFrame()
        pattern = f"quarantine_{run_id}.csv" if run_id and run_id != "All" else "quarantine_*.csv"
        frames: list[pd.DataFrame] = []
        for csv_path in sorted(q_dir.glob(pattern), reverse=True):
            try:
                frames.append(pd.read_csv(csv_path))
            except Exception as exc:
                LOGGER.warning("Skipping unreadable quarantine CSV %s: %s", csv_path, exc)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def get_evaluation_report(self) -> Optional[dict[str, Any]]:
        path = self.config.paths.ml_reports_dir / EVAL_REPORT_JSON
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def get_training_summary(self) -> Optional[dict[str, Any]]:
        path = self.config.paths.models_dir / TRAINING_SUMMARY_FILENAME
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def predict_single_observation(self, payload: dict[str, Any]) -> PredictionResult:
        """Run live inference via the saved model bundle without mutating the database."""
        artifact_path: Path = self.config.paths.models_dir / BEST_MODEL_FILENAME
        service = PredictionService(artifact_path=artifact_path, config=self.config)
        return service.predict_one(payload)
