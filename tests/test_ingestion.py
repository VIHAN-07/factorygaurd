"""Unit tests for the CSV ingestion engine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.ingest import IngestionError, ingest_csv, normalize_column_name


def test_normalize_column_name_handles_brackets_and_spaces() -> None:
    assert normalize_column_name("Air temperature [K]") == "air_temperature_k"
    assert normalize_column_name("Rotational speed (rpm)") == "rotational_speed_rpm"
    assert normalize_column_name("Product ID") == "product_id"
    assert normalize_column_name("  Tool wear [min] ") == "tool_wear_min"


def test_ingest_valid_csv_normalises_bracketed_headers(
    tmp_path: Path, synthetic_raw_df: pd.DataFrame
) -> None:
    csv_path = tmp_path / "valid.csv"
    synthetic_raw_df.to_csv(csv_path, index=False)

    result = ingest_csv(csv_path)
    assert result.schema_valid is True
    assert result.records_received == len(synthetic_raw_df)
    assert result.duplicate_udi_count == 0
    assert result.is_simulated is False
    assert "air_temperature_k" in result.dataframe.columns
    assert "actual_failure" in result.dataframe.columns
    assert "_source_row_number" in result.dataframe.columns


def test_ingest_ucimlrepo_header_variant(tmp_path: Path) -> None:
    csv_path = tmp_path / "uci_variant.csv"
    pd.DataFrame(
        [
            {
                "UID": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature": 298.1,
                "Process temperature": 308.6,
                "Rotational speed": 1551,
                "Torque": 42.8,
                "Tool wear": 0,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        ]
    ).to_csv(csv_path, index=False)

    result = ingest_csv(csv_path)
    assert result.schema_valid is True
    assert "udi" in result.dataframe.columns
    assert "actual_failure" in result.dataframe.columns
    assert "rotational_speed_rpm" in result.dataframe.columns


def test_ingest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_csv(tmp_path / "does_not_exist.csv")


def test_ingest_wrong_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "input.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(IngestionError):
        ingest_csv(bad_file)


def test_ingest_missing_required_columns_flagged(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_schema.csv"
    pd.DataFrame([{"UDI": 1, "Type": "L", "Torque": 40.0}]).to_csv(csv_path, index=False)
    result = ingest_csv(csv_path)
    assert result.schema_valid is False
    assert "air_temperature_k" in result.missing_required_columns
    assert "product_id" in result.missing_required_columns


def test_ingest_detects_duplicate_udis_and_empty_headers(tmp_path: Path) -> None:
    dup_csv = tmp_path / "dups.csv"
    pd.DataFrame(
        [
            {
                "UDI": 10,
                "Product ID": "L1",
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 12,
            },
            {
                "UDI": 10,
                "Product ID": "L2",
                "Type": "L",
                "Air temperature [K]": 300.5,
                "Process temperature [K]": 310.5,
                "Rotational speed [rpm]": 1510,
                "Torque [Nm]": 41.0,
                "Tool wear [min]": 15,
            },
        ]
    ).to_csv(dup_csv, index=False)
    result = ingest_csv(dup_csv)
    assert result.duplicate_udi_count == 1

    # Header-only empty CSV
    empty_rows_csv = tmp_path / "empty_rows.csv"
    pd.DataFrame(columns=["UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]).to_csv(empty_rows_csv, index=False)
    empty_res = ingest_csv(empty_rows_csv)
    assert empty_res.schema_valid is True
    assert empty_res.records_received == 0

    # Zero-byte file
    zero_csv = tmp_path / "zero.csv"
    zero_csv.write_text("", encoding="utf-8")
    with pytest.raises(IngestionError):
        ingest_csv(zero_csv)
