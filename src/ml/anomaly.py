"""Independent unsupervised anomaly detection module using Isolation Forest.

Important Conceptual Distinction:
    An **anomaly** is an observation that lies in a sparse/unusual region of
    sensor feature space relative to typical operations. It is **NOT**
    automatically a machine failure. Supervised classification estimates risk
    against historical failure labels; Isolation Forest flags unusual sensor
    patterns even for previously unseen operating regimes.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_VERSION, VALID_PRODUCT_TYPES, AppConfig, load_config
from src.database import FactoryGuardRepository, create_db_engine, init_database_schema
from src.ingestion.ingest import utc_now_naive
from src.logging_config import get_logger, setup_logging
from src.ml.schema import (
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    assert_no_leakage_columns,
    prepare_model_features,
)

LOGGER = get_logger("ml.anomaly")

ANOMALY_ARTIFACT_FILENAME = "isolation_forest_latest.joblib"
ANOMALY_METADATA_FILENAME = "isolation_forest_metadata.json"


def build_anomaly_pipeline(
    contamination: float = 0.035,
    n_estimators: int = 250,
    random_seed: int = 42,
) -> Pipeline:
    """Build preprocessing + Isolation Forest pipeline over non-leaking sensor features."""
    assert_no_leakage_columns(list(MODEL_NUMERIC_FEATURES) + list(MODEL_CATEGORICAL_FEATURES))

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(MODEL_NUMERIC_FEATURES),
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                categories=[list(VALID_PRODUCT_TYPES)],
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                list(MODEL_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "detector",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination=contamination,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _normalize_anomaly_risk(
    raw_scores: np.ndarray,
    ref_min: float,
    ref_max: float,
) -> np.ndarray:
    """Map Isolation Forest decision_function scores to a 0-100 display index.

    Higher normalized index means MORE unusual (lower raw score).
    Explicitly NOT a calibrated probability of failure.
    """
    span = max(ref_max - ref_min, 1e-9)
    scaled = ((ref_max - raw_scores) / span) * 100.0
    return np.clip(np.round(scaled, 2), 0.0, 100.0)


def train_anomaly_detector(
    df: pd.DataFrame,
    config: Optional[AppConfig] = None,
    contamination: Optional[float] = None,
    model_version: Optional[str] = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Fit Isolation Forest on sensor features (without using target labels)."""
    cfg = config or load_config()
    active_contamination = (
        contamination if contamination is not None else cfg.ml.anomaly_contamination
    )
    if df.empty or len(df) < 20:
        raise ValueError("Need at least 20 observations to fit Isolation Forest.")

    # Explicitly pass ONLY approved sensor features (never target or failure flags).
    X = prepare_model_features(df)
    pipeline = build_anomaly_pipeline(
        contamination=active_contamination,
        random_seed=cfg.ml.random_seed,
    )
    pipeline.fit(X)

    raw_scores = pipeline.decision_function(X)
    preds = pipeline.predict(X)
    is_anomaly = (preds == -1).astype(int)
    ref_min = float(np.percentile(raw_scores, 1))
    ref_max = float(np.percentile(raw_scores, 99))

    version = model_version or f"isoforest_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    artifact_path = cfg.paths.models_dir / ANOMALY_ARTIFACT_FILENAME
    metadata_path = cfg.paths.models_dir / ANOMALY_METADATA_FILENAME
    versioned_path = cfg.paths.models_dir / f"{version}.joblib"

    anomaly_count = int(is_anomaly.sum())
    overlap_stats: dict[str, Any] = {}
    if "actual_failure" in df.columns and df["actual_failure"].notna().any():
        labelled = df["actual_failure"].notna().to_numpy()
        y_true = df.loc[labelled, "actual_failure"].astype(int).to_numpy()
        anom_sub = is_anomaly[labelled]
        overlap_stats = {
            "labelled_rows": int(labelled.sum()),
            "anomalies_with_failure": int(((anom_sub == 1) & (y_true == 1)).sum()),
            "anomalies_without_failure": int(((anom_sub == 1) & (y_true == 0)).sum()),
            "failures_not_flagged_anomaly": int(((anom_sub == 0) & (y_true == 1)).sum()),
            "note": (
                "Post-hoc descriptive overlap only; Isolation Forest did NOT see "
                "failure labels during fitting."
            ),
        }

    bundle = {
        "model_version": version,
        "algorithm": "IsolationForest",
        "feature_version": FEATURE_VERSION,
        "feature_columns": list(X.columns),
        "contamination": active_contamination,
        "score_ref_min": ref_min,
        "score_ref_max": ref_max,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": pipeline,
    }
    metadata = {
        "model_version": version,
        "model_name": "FactoryGuard Isolation Forest Anomaly Detector",
        "algorithm": "IsolationForest",
        "model_type": "anomaly_detection",
        "feature_version": FEATURE_VERSION,
        "contamination": active_contamination,
        "training_rows": int(len(df)),
        "anomalies_detected_in_fit": anomaly_count,
        "anomaly_rate_pct": round(100.0 * anomaly_count / len(df), 3),
        "score_ref_min": round(ref_min, 6),
        "score_ref_max": round(ref_max, 6),
        "overlap_with_historical_failures": overlap_stats,
        "artifact_location": str(artifact_path.relative_to(cfg.paths.root))
        if artifact_path.is_relative_to(cfg.paths.root)
        else str(artifact_path),
        "trained_at_utc": bundle["trained_at_utc"],
    }

    if save_artifacts:
        cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)
        joblib.dump(bundle, versioned_path)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        LOGGER.info(
            "Saved Isolation Forest artifact %s (anomalies=%d / %d, %.2f%%)",
            artifact_path,
            anomaly_count,
            len(df),
            metadata["anomaly_rate_pct"],
        )

    return {"bundle": bundle, "metadata": metadata, "artifact_path": artifact_path}


def load_anomaly_bundle(artifact_path: Path) -> dict[str, Any]:
    """Load and validate a persisted Isolation Forest artifact bundle."""
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Anomaly detector artifact not found at {artifact_path}. "
            "Run `python -m src.ml.anomaly` first."
        )
    bundle = joblib.load(artifact_path)
    required_keys = {"model_version", "pipeline", "score_ref_min", "score_ref_max"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError(f"Corrupt or incompatible anomaly detector bundle at {artifact_path}.")
    return bundle


def score_anomalies(df: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Return anomaly flags, raw scores, and 0-100 unusualness indices."""
    X = prepare_model_features(df)
    pipeline: Pipeline = bundle["pipeline"]
    raw_scores = pipeline.decision_function(X)
    preds = pipeline.predict(X)
    norm_risk = _normalize_anomaly_risk(
        raw_scores,
        float(bundle["score_ref_min"]),
        float(bundle["score_ref_max"]),
    )

    return pd.DataFrame(
        {
            "is_anomaly": (preds == -1).astype(int),
            "anomaly_score": np.round(raw_scores, 6),
            "normalized_anomaly_risk": norm_risk,
            "model_version": bundle["model_version"],
        },
        index=df.index,
    )


def score_and_persist_anomalies(
    repo: FactoryGuardRepository,
    artifact_path: Path,
    register_metadata: Optional[dict[str, Any]] = None,
) -> int:
    """Score all observations in the DB with Isolation Forest and upsert results."""
    bundle = load_anomaly_bundle(artifact_path)
    obs_df = repo.fetch_observations_df(include_simulated=True)
    if obs_df.empty:
        LOGGER.warning("No observations found in database to score for anomalies.")
        return 0

    if register_metadata is not None:
        repo.register_model(
            model_version=register_metadata["model_version"],
            model_name=register_metadata["model_name"],
            algorithm=register_metadata["algorithm"],
            model_type="anomaly_detection",
            metrics=register_metadata,
            artifact_location=register_metadata["artifact_location"],
            feature_version=register_metadata["feature_version"],
            decision_threshold=register_metadata["contamination"],
            is_active=True,
            notes="Unsupervised Isolation Forest fitted without target labels.",
        )

    scored = score_anomalies(obs_df, bundle)
    now = utc_now_naive()
    records = [
        {
            "observation_id": int(obs_id),
            "model_version": str(bundle["model_version"]),
            "is_anomaly": int(is_anom),
            "anomaly_score": float(raw_s),
            "normalized_anomaly_risk": float(norm_r),
            "scored_at": now,
        }
        for obs_id, is_anom, raw_s, norm_r in zip(
            obs_df["observation_id"],
            scored["is_anomaly"],
            scored["anomaly_score"],
            scored["normalized_anomaly_risk"],
        )
    ]
    count = repo.upsert_anomaly_scores(records)
    LOGGER.info("Persisted %d anomaly scores (model=%s)", count, bundle["model_version"])
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Isolation Forest anomaly detector and score database observations."
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=None,
        help="Expected anomaly fraction for Isolation Forest (defaults to config value).",
    )
    parser.add_argument(
        "--include-simulated",
        action="store_true",
        help="Include simulated demo rows when fitting (default: official dataset only).",
    )
    return parser.parse_args()


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)
    args = parse_args()

    engine = create_db_engine(cfg.database)
    init_database_schema(engine)
    repo = FactoryGuardRepository(engine)

    train_df = repo.fetch_observations_df(include_simulated=args.include_simulated)
    if train_df.empty:
        LOGGER.error("Database has no observations. Run `python -m src.pipeline` first.")
        return 1

    result = train_anomaly_detector(
        train_df,
        config=cfg,
        contamination=args.contamination,
        save_artifacts=True,
    )
    score_and_persist_anomalies(
        repo=repo,
        artifact_path=result["artifact_path"],
        register_metadata=result["metadata"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
