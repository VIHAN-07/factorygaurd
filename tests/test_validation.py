"""Unit tests for data-quality validation, quarantine, and scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.processing.quality_report import save_quality_report
from src.processing.validate import (
    IssueSeverity,
    compute_quality_score,
    validate_dataframe,
    write_quarantine_artifacts,
)


def _base_valid_rows() -> list[dict[str, object]]:
    return [
        {
            "udi": 1,
            "product_id": "M100",
            "product_type": "M",
            "air_temperature_k": 300.0,
            "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1500.0,
            "torque_nm": 40.0,
            "tool_wear_min": 50.0,
            "actual_failure": 0,
            "_source_row_number": 1,
        },
        {
            "udi": 2,
            "product_id": "L101",
            "product_type": "L",
            "air_temperature_k": 301.0,
            "process_temperature_k": 311.0,
            "rotational_speed_rpm": 1480.0,
            "torque_nm": 42.0,
            "tool_wear_min": 80.0,
            "actual_failure": 0,
            "_source_row_number": 2,
        },
    ]


def test_validate_clean_batch_scores_100() -> None:
    df = pd.DataFrame(_base_valid_rows())
    res = validate_dataframe(df, run_id="run_clean")
    assert res.schema_valid is True
    assert res.records_valid == 2
    assert res.records_rejected == 0
    assert res.quality_score == 100.0
    assert (res.valid_df["quality_status"] == "VALID").all()


def test_validate_catches_all_critical_error_types_and_quarantines(tmp_path: Path) -> None:
    rows = _base_valid_rows() + [
        # Duplicate UDI
        {**_base_valid_rows()[0], "product_id": "M100_DUP", "_source_row_number": 3},
        # Negative RPM
        {**_base_valid_rows()[0], "udi": 4, "rotational_speed_rpm": -100, "_source_row_number": 4},
        # Negative torque
        {**_base_valid_rows()[0], "udi": 5, "torque_nm": -5.0, "_source_row_number": 5},
        # Invalid product_type
        {**_base_valid_rows()[0], "udi": 6, "product_type": "Z", "_source_row_number": 6},
        # Missing air temperature
        {**_base_valid_rows()[0], "udi": 7, "air_temperature_k": np.nan, "_source_row_number": 7},
        # Invalid target value
        {**_base_valid_rows()[0], "udi": 8, "actual_failure": 9, "_source_row_number": 8},
        # Non-numeric torque string
        {**_base_valid_rows()[0], "udi": 9, "torque_nm": "corrupt", "_source_row_number": 9},
        # Negative tool wear
        {**_base_valid_rows()[0], "udi": 10, "tool_wear_min": -3.0, "_source_row_number": 10},
    ]
    res = validate_dataframe(pd.DataFrame(rows), run_id="run_dirty")
    assert res.records_valid == 2
    assert res.records_rejected == 8
    assert res.duplicate_udi_count == 1
    assert res.quality_score < 25.0

    categories = {i.issue_category for i in res.issues if i.severity == IssueSeverity.CRITICAL}
    assert {"DUPLICATE_UDI", "INVALID_NUMERIC_RANGE", "INVALID_CATEGORY", "MISSING_VALUE", "INVALID_TARGET", "INVALID_TYPE"}.issubset(categories)

    q_csv, q_json = write_quarantine_artifacts(res, tmp_path / "quarantine")
    assert q_csv is not None and q_csv.exists()
    assert q_json is not None and q_json.exists()
    manifest = json.loads(q_json.read_text(encoding="utf-8"))
    assert manifest["records_quarantined"] == 8

    rep_json, rep_md = save_quality_report(res, tmp_path / "reports", source="dirty.csv")
    assert rep_json.exists() and rep_md.exists()


def test_unusual_valid_observation_gets_warning_but_is_retained() -> None:
    rows = _base_valid_rows()
    rows[0]["torque_nm"] = 92.0  # > warning (85 Nm) but < critical (500 Nm)
    rows[0]["process_temperature_k"] = 296.0  # below air temp by 4 K -> physical consistency WARNING
    res = validate_dataframe(pd.DataFrame(rows), run_id="run_warn")
    assert res.records_valid == 2
    assert res.records_rejected == 0
    assert res.warning_count >= 2
    assert res.valid_df.loc[0, "quality_status"] == "WARNING"
    assert 80.0 <= res.quality_score < 100.0


def test_quality_score_edge_cases() -> None:
    score_empty, _ = compute_quality_score(0, 0, 0, 0, 0, 0, True)
    assert score_empty == 0.0
    score_schema_fail, _ = compute_quality_score(10, 0, 0, 0, 0, 0, False)
    assert score_schema_fail == 0.0
