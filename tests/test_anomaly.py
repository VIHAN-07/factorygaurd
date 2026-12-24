"""Tests for unsupervised Isolation Forest anomaly detection."""

from __future__ import annotations

import pandas as pd

from src.config import AppConfig
from src.ml.anomaly import load_anomaly_bundle, score_anomalies, train_anomaly_detector


def test_isolation_forest_trains_persists_and_flags_extreme_outlier(
    temp_config: AppConfig, synthetic_raw_df: pd.DataFrame
) -> None:
    df = synthetic_raw_df.rename(
        columns={
            "UDI": "udi",
            "Product ID": "product_id",
            "Type": "product_type",
            "Air temperature [K]": "air_temperature_k",
            "Process temperature [K]": "process_temperature_k",
            "Rotational speed [rpm]": "rotational_speed_rpm",
            "Torque [Nm]": "torque_nm",
            "Tool wear [min]": "tool_wear_min",
            "Target": "actual_failure",
        }
    )
    res = train_anomaly_detector(df, config=temp_config, contamination=0.05, save_artifacts=True)
    bundle = load_anomaly_bundle(res["artifact_path"])

    extreme_row = pd.DataFrame(
        [
            {
                "product_type": "H",
                "air_temperature_k": 345.0,
                "process_temperature_k": 390.0,
                "rotational_speed_rpm": 4500.0,
                "torque_nm": 180.0,
                "tool_wear_min": 400.0,
            }
        ]
    )
    scored = score_anomalies(extreme_row, bundle)
    assert int(scored.loc[0, "is_anomaly"]) == 1
    assert 0.0 <= float(scored.loc[0, "normalized_anomaly_risk"]) <= 100.0
