"""Data cleaning and type normalisation separated from ingestion and validation."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.config import FAILURE_MODE_FLAGS
from src.logging_config import get_logger

LOGGER = get_logger("processing.clean")


def resolve_failure_type(row: pd.Series) -> Optional[str]:
    """Resolve a human-readable failure mode label without modifying ground-truth target.

    Precedence:
    1. Existing non-empty ``failure_type`` column when present.
    2. Active binary failure flags (``twf``, ``hdf``, ``pwf``, ``osf``, ``rnf``).
       - Exactly one flag = 1 -> that flag name (e.g. ``'HDF'``).
       - Multiple flags = 1 -> joined uppercase names sorted (e.g. ``'OSF+PWF'``).
       - No flags = 1 and ``actual_failure == 1`` -> ``'Unspecified Failure'``.
       - No flags = 1 and ``actual_failure == 0`` -> ``'No Failure'``.
    3. If ``actual_failure`` is absent/null (unlabelled live batch) -> ``None``.
    """
    existing = row.get("failure_type")
    if existing is not None and not pd.isna(existing) and str(existing).strip():
        return str(existing).strip()

    present_flags = [f for f in FAILURE_MODE_FLAGS if f in row.index]
    active_flags: list[str] = []
    for flag in present_flags:
        val = row.get(flag)
        if val is not None and not pd.isna(val):
            try:
                if int(float(val)) == 1:
                    active_flags.append(flag.upper())
            except (TypeError, ValueError):
                continue

    if active_flags:
        return "+".join(sorted(active_flags))

    actual_failure = row.get("actual_failure")
    if actual_failure is None or pd.isna(actual_failure):
        return None
    if int(float(actual_failure)) == 1:
        return "Unspecified Failure"
    return "No Failure"


def clean_observations(valid_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and cast validated observations while preserving source identifiers.

    Documented missing-value strategy:
    - Required identifier and sensor fields are already enforced by validation
      (rows missing them are quarantined before reaching this function).
    - Optional ``actual_failure`` values remain nullable ``Int64`` for unlabelled
      inference batches.
    - Optional ``failure_type`` is derived cleanly from binary mode flags when
      available and left ``None`` on unlabelled records.
    """
    if valid_df.empty:
        return valid_df.copy()

    df = valid_df.copy()

    # Standardise types & strip strings
    df["udi"] = pd.to_numeric(df["udi"], errors="raise").astype("int64")
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["product_type"] = df["product_type"].astype(str).str.strip().str.upper()

    float_cols = (
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    )
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")

    if "actual_failure" in df.columns:
        df["actual_failure"] = pd.to_numeric(df["actual_failure"], errors="coerce").astype("Int64")
    else:
        df["actual_failure"] = pd.Series([pd.NA] * len(df), dtype="Int64", index=df.index)

    if "failure_type" in df.columns or any(f in df.columns for f in FAILURE_MODE_FLAGS):
        df["failure_type"] = df.apply(resolve_failure_type, axis=1)
    else:
        df["failure_type"] = None

    if "quality_status" not in df.columns:
        df["quality_status"] = "VALID"

    # Drop internal helper column before storage/feature engineering
    if "_source_row_number" in df.columns:
        df = df.drop(columns=["_source_row_number"])

    # Standardise column ordering for downstream readability
    ordered_cols = [
        "udi",
        "product_id",
        "product_type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "actual_failure",
        "failure_type",
        "quality_status",
    ]
    extra_cols = [c for c in df.columns if c not in ordered_cols]
    cleaned = df[ordered_cols + extra_cols].reset_index(drop=True)

    LOGGER.info("Cleaned %d validated observations (columns=%d)", len(cleaned), len(cleaned.columns))
    return cleaned
