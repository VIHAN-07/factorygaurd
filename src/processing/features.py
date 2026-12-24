"""Physically grounded, zero-leakage feature engineering for FactoryGuard.

All transformations are deterministic row-wise functions using SI/documented
units and fixed domain constants. No dataset-level mean/std statistics are
computed here, eliminating train/test leakage and training-serving skew.
Scaling and categorical encoding happen strictly inside Scikit-learn pipelines
fitted on the training split only.
"""

from __future__ import annotations

import math
from typing import Final

import pandas as pd

# Fixed reference constant for normalising tool wear (approx. upper typical wear cycle)
TOOL_WEAR_REFERENCE_MIN: Final[float] = 240.0
RPM_TO_RAD_PER_SEC: Final[float] = (2.0 * math.pi) / 60.0

RAW_MODEL_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)

RAW_MODEL_CATEGORICAL_FEATURES: Final[tuple[str, ...]] = ("product_type",)

DERIVED_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "temp_diff_k",
    "temp_ratio",
    "angular_velocity_rad_s",
    "mechanical_power_w",
    "tool_wear_norm",
    "overstrain_proxy_min_nm",
    "mean_operating_temp_k",
)

FEATURE_DOCUMENTATION: Final[dict[str, str]] = {
    "temp_diff_k": "process_temperature_k - air_temperature_k [K]; heat dissipation gap.",
    "temp_ratio": "process_temperature_k / air_temperature_k [dimensionless].",
    "angular_velocity_rad_s": "rotational_speed_rpm * (2*pi / 60) [rad/s].",
    "mechanical_power_w": "torque_nm * angular_velocity_rad_s [W]; mechanical power proxy.",
    "tool_wear_norm": f"tool_wear_min / {TOOL_WEAR_REFERENCE_MIN} [dimensionless reference ratio].",
    "overstrain_proxy_min_nm": "tool_wear_min * torque_nm [min*Nm]; combined wear-load stress.",
    "mean_operating_temp_k": "(air_temperature_k + process_temperature_k) / 2 [K].",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append physically derived sensor features without altering source columns.

    Guaranteed not to reference ``actual_failure``, ``failure_type``, failure
    mode flags (``twf..rnf``), ``udi``, or ``product_id``.
    """
    required = set(RAW_MODEL_NUMERIC_FEATURES)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing sensor columns: {missing}")

    out = df.copy()
    air_t = out["air_temperature_k"].astype("float64")
    proc_t = out["process_temperature_k"].astype("float64")
    rpm = out["rotational_speed_rpm"].astype("float64")
    torque = out["torque_nm"].astype("float64")
    wear = out["tool_wear_min"].astype("float64")

    # 1. Thermal difference and ratio (Kelvin)
    out["temp_diff_k"] = proc_t - air_t
    out["temp_ratio"] = proc_t / air_t.where(air_t > 0.0)
    out["mean_operating_temp_k"] = 0.5 * (air_t + proc_t)

    # 2. Rotational speed -> angular velocity [rad/s] -> mechanical power [W]
    omega = rpm * RPM_TO_RAD_PER_SEC
    out["angular_velocity_rad_s"] = omega
    out["mechanical_power_w"] = torque * omega

    # 3. Fixed-reference tool wear normalisation and wear-torque overstrain proxy
    out["tool_wear_norm"] = wear / TOOL_WEAR_REFERENCE_MIN
    out["overstrain_proxy_min_nm"] = wear * torque

    return out
