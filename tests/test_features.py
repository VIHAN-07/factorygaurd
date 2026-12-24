"""Unit tests for feature engineering, units, and strict data-leakage guards."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.ml.schema import assert_no_leakage_columns, prepare_model_features
from src.processing.features import TOOL_WEAR_REFERENCE_MIN, engineer_features


def test_derived_features_exact_physical_formulas() -> None:
    df = pd.DataFrame(
        [
            {
                "product_type": "M",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.5,
                "rotational_speed_rpm": 1200.0,
                "torque_nm": 50.0,
                "tool_wear_min": 120.0,
            }
        ]
    )
    out = engineer_features(df)
    row = out.iloc[0]
    expected_omega = 1200.0 * (2.0 * math.pi / 60.0)
    expected_power = 50.0 * expected_omega

    assert math.isclose(row["temp_diff_k"], 10.5, rel_tol=1e-9)
    assert math.isclose(row["temp_ratio"], 310.5 / 300.0, rel_tol=1e-9)
    assert math.isclose(row["mean_operating_temp_k"], 305.25, rel_tol=1e-9)
    assert math.isclose(row["angular_velocity_rad_s"], expected_omega, rel_tol=1e-9)
    assert math.isclose(row["mechanical_power_w"], expected_power, rel_tol=1e-9)
    assert math.isclose(row["tool_wear_norm"], 120.0 / TOOL_WEAR_REFERENCE_MIN, rel_tol=1e-9)
    assert math.isclose(row["overstrain_proxy_min_nm"], 6000.0, rel_tol=1e-9)


def test_engineer_features_missing_column_raises() -> None:
    with pytest.raises(ValueError, match="missing sensor columns"):
        engineer_features(pd.DataFrame([{"air_temperature_k": 300.0}]))


@pytest.mark.parametrize(
    "forbidden_col",
    ["actual_failure", "target", "failure_type", "twf", "hdf", "udi", "product_id", "batch_id"],
)
def test_leakage_guard_rejects_forbidden_columns(forbidden_col: str) -> None:
    with pytest.raises(ValueError, match="Data-leakage guard triggered"):
        assert_no_leakage_columns(["air_temperature_k", forbidden_col])


def test_prepare_model_features_drops_ids_and_targets() -> None:
    df = pd.DataFrame(
        [
            {
                "udi": 1,
                "product_id": "M14860",
                "product_type": "m",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 50.0,
                "actual_failure": 1,
                "failure_type": "HDF",
            }
        ]
    )
    X = prepare_model_features(df)
    assert "udi" not in X.columns
    assert "product_id" not in X.columns
    assert "actual_failure" not in X.columns
    assert "failure_type" not in X.columns
    assert X.loc[0, "product_type"] == "M"
