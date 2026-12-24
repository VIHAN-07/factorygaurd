"""Reusable CSV ingestion engine with schema inspection and column normalisation.

Supports both the official ``ucimlrepo`` export format (e.g. ``Air temperature``,
``Machine failure``, binary failure-mode flags ``TWF..RNF``) and the alternate
UCI/CSV format (e.g. ``Air temperature [K]``, ``Target``, ``Failure Type``).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, Optional

import pandas as pd

from src.config import REQUIRED_RAW_BASE_COLUMNS
from src.logging_config import get_logger

LOGGER = get_logger("ingestion.ingest")

# Maps normalised source header variants to FactoryGuard canonical column names.
COLUMN_ALIAS_MAP: Final[dict[str, str]] = {
    "udi": "udi",
    "uid": "udi",
    "product_id": "product_id",
    "type": "product_type",
    "product_type": "product_type",
    "air_temperature": "air_temperature_k",
    "air_temperature_k": "air_temperature_k",
    "process_temperature": "process_temperature_k",
    "process_temperature_k": "process_temperature_k",
    "rotational_speed": "rotational_speed_rpm",
    "rotational_speed_rpm": "rotational_speed_rpm",
    "torque": "torque_nm",
    "torque_nm": "torque_nm",
    "tool_wear": "tool_wear_min",
    "tool_wear_min": "tool_wear_min",
    "machine_failure": "actual_failure",
    "target": "actual_failure",
    "actual_failure": "actual_failure",
    "failure_type": "failure_type",
    "twf": "twf",
    "hdf": "hdf",
    "pwf": "pwf",
    "osf": "osf",
    "rnf": "rnf",
}

EXPECTED_SCHEMA_DESCRIPTION: Final[dict[str, str]] = {
    "udi": "Unique row observation identifier (source integer)",
    "product_id": "Product quality variant & serial code (NOT a persistent machine ID)",
    "product_type": "Product quality variant category: L, M, or H",
    "air_temperature_k": "Air temperature in Kelvin [K]",
    "process_temperature_k": "Process temperature in Kelvin [K]",
    "rotational_speed_rpm": "Rotational speed in revolutions per minute [rpm]",
    "torque_nm": "Torque in Newton-metres [Nm]",
    "tool_wear_min": "Cumulative tool wear in minutes [min]",
}


class IngestionError(RuntimeError):
    """Raised when a source file cannot be read or fails structural validation."""


@dataclass
class IngestionResult:
    """Structured outcome returned by :func:`ingest_csv`."""

    run_id: str
    source: str
    source_path: Path
    started_at: datetime
    completed_at: datetime
    records_received: int
    duplicate_udi_count: int
    duplicate_row_count: int
    raw_columns: list[str]
    column_mapping: dict[str, str]
    dtype_summary: dict[str, str]
    missing_required_columns: list[str]
    is_simulated: bool
    dataframe: pd.DataFrame = field(repr=False)

    @property
    def duration_ms(self) -> int:
        return max(0, int((self.completed_at - self.started_at).total_seconds() * 1000))

    @property
    def schema_valid(self) -> bool:
        return len(self.missing_required_columns) == 0


def generate_run_id() -> str:
    """Create a sortable, collision-resistant pipeline execution identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return f"run_{stamp}_{suffix}"


def utc_now_naive() -> datetime:
    """Return current UTC timestamp without tzinfo for consistent MySQL/SQLite storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def normalize_column_name(name: str) -> str:
    """Convert arbitrary header formatting into lowercase snake_case tokens."""
    cleaned = str(name).strip().lower()
    cleaned = cleaned.replace("[", " ").replace("]", " ")
    cleaned = cleaned.replace("(", " ").replace(")", " ")
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = cleaned.strip("_")
    return cleaned


def _validate_csv_path(csv_path: Path) -> Path:
    """Ensure the requested CSV path exists, is a regular file, and uses .csv suffix."""
    resolved = csv_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Source CSV file not found: {resolved}")
    if not resolved.is_file():
        raise IngestionError(f"Source path is not a file: {resolved}")
    if resolved.suffix.lower() != ".csv":
        raise IngestionError(f"Unsupported file format '{resolved.suffix}'. Expected a '.csv' file.")
    return resolved


def _infer_simulated_flag(source_path: Path, explicit_flag: Optional[bool]) -> bool:
    """Detect whether the batch originates from the simulated demo generator."""
    if explicit_flag is not None:
        return explicit_flag
    lower_name = source_path.name.lower()
    return "demo" in lower_name or "simulated" in lower_name or "synthetic_batch" in lower_name


def ingest_csv(
    csv_path: Path | str,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    is_simulated: Optional[bool] = None,
) -> IngestionResult:
    """Load, inspect, and canonically rename columns from a raw CSV dataset.

    Note: ``UDI``-based duplicate counting performs source-identifier deduplication,
    not timestamp-based Change Data Capture (CDC).
    """
    started_at = utc_now_naive()
    resolved_run_id = run_id or generate_run_id()
    path_obj = _validate_csv_path(Path(csv_path))
    label = source_label or path_obj.name
    simulated = _infer_simulated_flag(path_obj, is_simulated)

    LOGGER.info("Starting ingestion run_id=%s source=%s simulated=%s", resolved_run_id, label, simulated)

    try:
        raw_df = pd.read_csv(path_obj, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise IngestionError(f"Source CSV file is empty (no columns or rows): {path_obj}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise IngestionError(f"Failed to parse CSV file '{path_obj}': {exc}") from exc

    raw_columns = [str(c) for c in raw_df.columns]
    column_mapping: dict[str, str] = {}
    canonical_names: list[str] = []
    seen_targets: set[str] = set()

    for orig_col in raw_columns:
        token = normalize_column_name(orig_col)
        canonical = COLUMN_ALIAS_MAP.get(token, token)
        if canonical in seen_targets:
            # Avoid silently collapsing duplicate headers; suffix duplicates for validation visibility.
            idx = 2
            candidate = f"{canonical}__dup{idx}"
            while candidate in seen_targets:
                idx += 1
                candidate = f"{canonical}__dup{idx}"
            LOGGER.warning(
                "Duplicate normalised column '%s' from raw header '%s'; renamed to '%s'",
                canonical,
                orig_col,
                candidate,
            )
            canonical = candidate
        seen_targets.add(canonical)
        column_mapping[orig_col] = canonical
        canonical_names.append(canonical)

    df = raw_df.copy()
    df.columns = canonical_names
    # Preserve 1-based data row position (excluding header) for quarantine auditability.
    df["_source_row_number"] = range(1, len(df) + 1)

    missing_required = [col for col in REQUIRED_RAW_BASE_COLUMNS if col not in df.columns]
    if missing_required:
        LOGGER.error(
            "Schema mismatch for run_id=%s: missing required columns %s",
            resolved_run_id,
            missing_required,
        )

    duplicate_udi_count = 0
    if "udi" in df.columns and not df.empty:
        udi_numeric = pd.to_numeric(df["udi"], errors="coerce")
        non_null_udis = udi_numeric.dropna()
        duplicate_udi_count = int(non_null_udis.duplicated(keep="first").sum())

    data_cols = [c for c in df.columns if c != "_source_row_number"]
    duplicate_row_count = int(df.duplicated(subset=data_cols, keep="first").sum()) if not df.empty else 0
    dtype_summary = {col: str(df[col].dtype) for col in data_cols}

    completed_at = utc_now_naive()
    LOGGER.info(
        "Ingestion complete run_id=%s received=%d dup_udi=%d dup_rows=%d missing_cols=%d duration_ms=%d",
        resolved_run_id,
        len(df),
        duplicate_udi_count,
        duplicate_row_count,
        len(missing_required),
        max(0, int((completed_at - started_at).total_seconds() * 1000)),
    )

    return IngestionResult(
        run_id=resolved_run_id,
        source=label,
        source_path=path_obj,
        started_at=started_at,
        completed_at=completed_at,
        records_received=len(df),
        duplicate_udi_count=duplicate_udi_count,
        duplicate_row_count=duplicate_row_count,
        raw_columns=raw_columns,
        column_mapping=column_mapping,
        dtype_summary=dtype_summary,
        missing_required_columns=missing_required,
        is_simulated=simulated,
        dataframe=df,
    )
