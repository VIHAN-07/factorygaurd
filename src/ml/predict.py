"""Reusable prediction service for single observations and database batch scoring."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd

from src.config import VALID_PRODUCT_TYPES, AppConfig, ValidationRules, load_config
from src.database import FactoryGuardRepository
from src.ingestion.ingest import utc_now_naive
from src.logging_config import get_logger
from src.ml.schema import assign_risk_category, prepare_model_features
from src.ml.train import BEST_MODEL_FILENAME

LOGGER = get_logger("ml.predict")

REQUIRED_INFERENCE_FIELDS = (
    "product_type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for one observation."""

    model_version: str
    predicted_failure: int
    failure_probability: float
    risk_category: str
    decision_threshold: float
    prediction_timestamp: str
    disclaimer: str = (
        "Prototype score on synthetic UCI AI4I 2020 features; not calibrated for "
        "safety-critical maintenance decisions."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_inference_record(
    record: dict[str, Any],
    rules: Optional[ValidationRules] = None,
) -> dict[str, Any]:
    """Validate and coerce a single incoming sensor payload before prediction."""
    active_rules = rules or ValidationRules()
    missing = [f for f in REQUIRED_INFERENCE_FIELDS if f not in record or record[f] is None]
    if missing:
        raise ValueError(f"Missing required sensor fields for prediction: {missing}")

    ptype = str(record["product_type"]).strip().upper()
    if ptype not in VALID_PRODUCT_TYPES:
        raise ValueError(
            f"Invalid product_type '{record['product_type']}'. Expected one of {VALID_PRODUCT_TYPES}."
        )

    bounds = {
        "air_temperature_k": (active_rules.air_temp_critical_min_k, active_rules.air_temp_critical_max_k, "K"),
        "process_temperature_k": (
            active_rules.process_temp_critical_min_k,
            active_rules.process_temp_critical_max_k,
            "K",
        ),
        "rotational_speed_rpm": (
            active_rules.rotational_speed_critical_min_rpm,
            active_rules.rotational_speed_critical_max_rpm,
            "rpm",
        ),
        "torque_nm": (active_rules.torque_critical_min_nm, active_rules.torque_critical_max_nm, "Nm"),
        "tool_wear_min": (
            active_rules.tool_wear_critical_min_min,
            active_rules.tool_wear_critical_max_min,
            "min",
        ),
    }
    cleaned: dict[str, Any] = {"product_type": ptype}
    for col, (lo, hi, unit) in bounds.items():
        try:
            val = float(record[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be numeric, got '{record[col]}'.") from exc
        if not math.isfinite(val):
            raise ValueError(f"Field '{col}' must be a finite number, got '{record[col]}'.")
        if val < lo or val > hi:
            raise ValueError(
                f"Field '{col}'={val} {unit} is outside valid physical bounds [{lo}, {hi}] {unit}."
            )
        cleaned[col] = val

    return cleaned


class PredictionService:
    """Loads a saved classifier bundle and serves validated predictions."""

    def __init__(
        self,
        artifact_path: Optional[Path] = None,
        config: Optional[AppConfig] = None,
    ) -> None:
        self.config = config or load_config()
        self.artifact_path = artifact_path or (self.config.paths.models_dir / BEST_MODEL_FILENAME)
        self.bundle = self._load_and_validate_bundle(self.artifact_path)
        self.model_version: str = str(self.bundle["model_version"])
        self.decision_threshold: float = float(self.bundle["decision_threshold"])
        self.medium_risk_ratio: float = float(
            self.bundle.get("medium_risk_ratio", self.config.ml.medium_risk_ratio)
        )
        self.min_medium_risk_threshold: float = float(
            self.bundle.get(
                "min_medium_risk_threshold", self.config.ml.min_medium_risk_threshold
            )
        )
        self.pipeline = self.bundle["pipeline"]

    @staticmethod
    def _load_and_validate_bundle(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run `python -m src.ml.train` first."
            )
        bundle = joblib.load(path)
        required = {"model_version", "decision_threshold", "pipeline", "feature_columns"}
        if not isinstance(bundle, dict) or not required.issubset(bundle.keys()):
            raise ValueError(f"Invalid or corrupt model bundle at {path}.")
        return bundle

    def predict_one(self, payload: dict[str, Any]) -> PredictionResult:
        """Validate and score a single sensor observation dictionary."""
        cleaned = validate_inference_record(payload, rules=self.config.validation)
        frame = pd.DataFrame([cleaned])
        scored = self.predict_dataframe(frame)
        row = scored.iloc[0]
        return PredictionResult(
            model_version=self.model_version,
            predicted_failure=int(row["predicted_failure"]),
            failure_probability=float(row["failure_probability"]),
            risk_category=str(row["risk_category"]),
            decision_threshold=self.decision_threshold,
            prediction_timestamp=utc_now_naive().isoformat(),
        )

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate probabilities, binary predictions, and risk categories for a batch."""
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "model_version",
                    "predicted_failure",
                    "failure_probability",
                    "risk_category",
                    "decision_threshold",
                ]
            )
        missing_cols = [c for c in REQUIRED_INFERENCE_FIELDS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Inference DataFrame missing required columns: {missing_cols}")

        X = prepare_model_features(df)
        expected_cols = list(self.bundle["feature_columns"])
        if list(X.columns) != expected_cols:
            raise ValueError(
                f"Inference feature schema mismatch: expected {expected_cols}, got {list(X.columns)}"
            )

        proba = self.pipeline.predict_proba(X)
        probs = proba[:, 1].astype(float) if proba.shape[1] > 1 else [0.0] * len(df)
        preds = [1 if p >= self.decision_threshold else 0 for p in probs]
        tiers = [
            assign_risk_category(
                float(p),
                decision_threshold=self.decision_threshold,
                medium_ratio=self.medium_risk_ratio,
                min_medium_threshold=self.min_medium_risk_threshold,
            )
            for p in probs
        ]
        return pd.DataFrame(
            {
                "model_version": self.model_version,
                "predicted_failure": preds,
                "failure_probability": [round(float(p), 6) for p in probs],
                "risk_category": tiers,
                "decision_threshold": self.decision_threshold,
            },
            index=df.index,
        )

    def score_and_persist_observations(
        self,
        repo: FactoryGuardRepository,
        batch_id: Optional[str] = None,
    ) -> int:
        """Score observations in the database and persist idempotent predictions."""
        obs_df = repo.fetch_observations_df(include_simulated=True)
        if batch_id is not None and not obs_df.empty:
            obs_df = obs_df.loc[obs_df["batch_id"] == batch_id].copy()
        if obs_df.empty:
            LOGGER.info("No matching observations to score.")
            return 0

        scored = self.predict_dataframe(obs_df)
        now: datetime = utc_now_naive()
        records = [
            {
                "observation_id": int(obs_id),
                "model_version": self.model_version,
                "predicted_failure": int(pred),
                "failure_probability": float(prob),
                "risk_category": str(tier),
                "decision_threshold": self.decision_threshold,
                "prediction_timestamp": now,
            }
            for obs_id, pred, prob, tier in zip(
                obs_df["observation_id"],
                scored["predicted_failure"],
                scored["failure_probability"],
                scored["risk_category"],
            )
        ]
        count = repo.upsert_predictions(records)
        LOGGER.info(
            "Persisted %d predictions (model_version=%s, threshold=%.2f)",
            count,
            self.model_version,
            self.decision_threshold,
        )
        return count


def main() -> int:
    """CLI entry point to batch-score all database observations with the saved classifier."""
    import argparse
    import sys

    from src.database import create_db_engine, init_database_schema
    from src.logging_config import setup_logging

    project_root = Path(__file__).resolve().parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)

    parser = argparse.ArgumentParser(
        description="Score database observations using the active FactoryGuard classifier."
    )
    parser.add_argument(
        "--batch-id",
        type=str,
        default=None,
        help="Optional pipeline run_id to score only one batch (default: all observations).",
    )
    args = parser.parse_args()

    engine = create_db_engine(cfg.database)
    init_database_schema(engine)
    repo = FactoryGuardRepository(engine)

    service = PredictionService(config=cfg)
    count = service.score_and_persist_observations(repo, batch_id=args.batch_id)
    LOGGER.info("Batch scoring complete: %d observation(s) scored.", count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
