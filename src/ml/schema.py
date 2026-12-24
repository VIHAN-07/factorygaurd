"""Shared ML feature schema, strict leakage guards, and risk-tier rules."""

from __future__ import annotations

from typing import Final

import pandas as pd

from src.processing.features import (
    DERIVED_FEATURE_COLUMNS,
    RAW_MODEL_CATEGORICAL_FEATURES,
    RAW_MODEL_NUMERIC_FEATURES,
    engineer_features,
)

MODEL_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    RAW_MODEL_NUMERIC_FEATURES + DERIVED_FEATURE_COLUMNS
)
MODEL_CATEGORICAL_FEATURES: Final[tuple[str, ...]] = RAW_MODEL_CATEGORICAL_FEATURES
ALL_MODEL_FEATURES: Final[tuple[str, ...]] = (
    MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES
)

# Columns explicitly forbidden from entering any predictive model or anomaly detector
FORBIDDEN_FEATURE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "actual_failure",
        "target",
        "machine_failure",
        "failure_type",
        "twf",
        "hdf",
        "pwf",
        "osf",
        "rnf",
        "udi",
        "product_id",
        "observation_id",
        "batch_id",
        "quality_status",
        "is_simulated",
        "ingested_at",
        "predicted_failure",
        "failure_probability",
        "risk_category",
        "is_anomaly",
        "anomaly_score",
    }
)

EXCLUSION_REASONS: Final[dict[str, str]] = {
    "actual_failure": "Binary classification target variable (outcome, not predictor).",
    "failure_type": "Direct target leakage — encodes the failure outcome mode.",
    "twf/hdf/pwf/osf/rnf": "Direct target leakage — binary indicators of the failure outcome.",
    "udi": "Arbitrary sequential row identifier with no physical causal meaning.",
    "product_id": "Serial identifier; raw codes introduce spurious memorisation/leakage.",
    "observation_id/batch_id/ingested_at/is_simulated/quality_status": (
        "Pipeline/database metadata unavailable at physical prediction time."
    ),
}

TARGET_COLUMN: Final[str] = "actual_failure"


def assert_no_leakage_columns(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError immediately if any identifier or target-leakage column appears."""
    leaked = sorted(set(c.lower() for c in feature_columns) & FORBIDDEN_FEATURE_COLUMNS)
    if leaked:
        raise ValueError(
            f"Data-leakage guard triggered! Forbidden columns present in model input: {leaked}"
        )


def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer derived sensor features and return ONLY approved model input columns."""
    enriched = engineer_features(df)
    missing_cats = [c for c in MODEL_CATEGORICAL_FEATURES if c not in enriched.columns]
    if missing_cats:
        raise ValueError(f"Missing required categorical feature columns: {missing_cats}")

    selected_cols = list(ALL_MODEL_FEATURES)
    assert_no_leakage_columns(selected_cols)
    features = enriched[selected_cols].copy()
    features["product_type"] = features["product_type"].astype(str).str.strip().str.upper()
    return features


def assign_risk_category(
    probability: float,
    decision_threshold: float,
    medium_ratio: float = 0.50,
    min_medium_threshold: float = 0.15,
) -> str:
    """Map an uncalibrated model score to Low / Medium / High Risk tier.

    Rules (documented prototype policy; NOT calibrated real-world failure odds):
    - High Risk: ``probability >= decision_threshold`` (validation-tuned threshold)
    - Medium Risk: ``medium_cutoff <= probability < decision_threshold``
      where ``medium_cutoff = min(decision_threshold * 0.9, max(min_medium_threshold, decision_threshold * medium_ratio))``
    - Low Risk: ``probability < medium_cutoff``
    """
    medium_cutoff = min(
        decision_threshold * 0.90,
        max(min_medium_threshold, decision_threshold * medium_ratio),
    )
    if probability >= decision_threshold:
        return "High Risk"
    if probability >= medium_cutoff:
        return "Medium Risk"
    return "Low Risk"
