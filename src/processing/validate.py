"""Configurable data-quality validation engine with quarantine support.

Distinguishes genuinely corrupt records (CRITICAL -> quarantined and excluded
from the analytical fact table) from unusual but potentially valid operating
states (WARNING -> retained with ``quality_status='WARNING'``) and metadata
notes (INFO -> retained).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config import (
    FAILURE_MODE_FLAGS,
    QUALITY_MAX_WARNING_PENALTY,
    QUALITY_WARNING_PENALTY_FACTOR,
    REQUIRED_RAW_BASE_COLUMNS,
    VALID_FAILURE_TYPES,
    VALID_PRODUCT_TYPES,
    VALID_TARGETS,
    ValidationRules,
)
from src.logging_config import get_logger

LOGGER = get_logger("processing.validate")


class IssueSeverity(str, Enum):
    """Severity levels for detected data-quality findings."""

    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass(frozen=True)
class QualityIssue:
    """Single validation finding attached to a pipeline run."""

    run_id: str
    record_identifier: Optional[str]
    source_row_number: Optional[int]
    column_name: str
    issue_category: str
    severity: IssueSeverity
    description: str
    observed_value: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["severity"] = self.severity.value
        return payload


@dataclass
class ValidationResult:
    """Outcome of running the validation engine over an ingested batch."""

    run_id: str
    total_records: int
    valid_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    issues: list[QualityIssue]
    missing_summary: dict[str, int]
    duplicate_udi_count: int
    duplicate_row_count: int
    schema_valid: bool
    quality_score: float
    component_scores: dict[str, float]

    @property
    def records_valid(self) -> int:
        return len(self.valid_df)

    @property
    def records_rejected(self) -> int:
        return len(self.quarantined_df)

    @property
    def critical_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.CRITICAL)

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.WARNING)

    @property
    def info_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == IssueSeverity.INFO)


def _format_value(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value)
    return text[:120]


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_finite_float(value: Any) -> Optional[float]:
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _parse_exact_int(value: Any) -> Optional[int]:
    parsed = _parse_finite_float(value)
    if parsed is None or not parsed.is_integer():
        return None
    return int(parsed)


def compute_quality_score(
    total_records: int,
    valid_records: int,
    warning_count: int,
    missing_required_cells: int,
    total_required_cells: int,
    duplicate_udi_count: int,
    schema_valid: bool,
) -> tuple[float, dict[str, float]]:
    """Compute a transparent, reproducible 0-100 data-quality score.

    Formula:
        base_score = (valid_records / total_records) * 100
        warning_penalty = min(15.0, (warning_count / total_records) * 100 * 0.25)
        overall_score = clamp(base_score - warning_penalty, 0, 100)

    If the batch fails schema validation or contains zero records, score is 0.0.
    """
    if not schema_valid or total_records <= 0:
        return 0.0, {
            "schema_score": 0.0 if not schema_valid else 100.0,
            "completeness_score": 0.0,
            "uniqueness_score": 0.0,
            "validity_score": 0.0,
            "warning_penalty": 0.0,
        }

    completeness = (
        100.0 * (1.0 - missing_required_cells / total_required_cells)
        if total_required_cells > 0
        else 100.0
    )
    uniqueness = 100.0 * (1.0 - duplicate_udi_count / total_records)
    validity = 100.0 * (valid_records / total_records)
    warning_penalty = min(
        QUALITY_MAX_WARNING_PENALTY,
        (warning_count / total_records) * 100.0 * QUALITY_WARNING_PENALTY_FACTOR,
    )
    overall = round(max(0.0, min(100.0, validity - warning_penalty)), 2)

    return overall, {
        "schema_score": 100.0,
        "completeness_score": round(max(0.0, completeness), 2),
        "uniqueness_score": round(max(0.0, uniqueness), 2),
        "validity_score": round(max(0.0, validity), 2),
        "warning_penalty": round(warning_penalty, 2),
    }


def validate_dataframe(
    df: pd.DataFrame,
    run_id: str,
    rules: Optional[ValidationRules] = None,
    require_target: bool = False,
) -> ValidationResult:
    """Validate ingested observations and split valid vs quarantined records.

    Policy notes:
    - Duplicate ``udi`` values keep the first occurrence and quarantine later ones.
    - Rows with only ``WARNING``/``INFO`` issues are retained and marked
      ``quality_status='WARNING'`` so rare operating extremes are not silently lost.
    - Rows with one or more ``CRITICAL`` issues are moved to ``quarantined_df``.
    """
    active_rules = rules or ValidationRules()
    issues: list[QualityIssue] = []

    missing_required_cols = [c for c in REQUIRED_RAW_BASE_COLUMNS if c not in df.columns]
    if require_target and "actual_failure" not in df.columns:
        missing_required_cols.append("actual_failure")

    if missing_required_cols:
        for col in missing_required_cols:
            issues.append(
                QualityIssue(
                    run_id=run_id,
                    record_identifier=None,
                    source_row_number=None,
                    column_name=col,
                    issue_category="SCHEMA_MISMATCH",
                    severity=IssueSeverity.CRITICAL,
                    description=f"Required column '{col}' is missing from input dataset.",
                )
            )
        quarantined = df.copy()
        if not quarantined.empty:
            quarantined["_quarantine_reasons"] = (
                f"Schema mismatch: missing {missing_required_cols}"
            )
            quarantined["_quarantine_categories"] = "SCHEMA_MISMATCH"
            quarantined["_quarantine_run_id"] = run_id
        score, components = compute_quality_score(
            total_records=len(df),
            valid_records=0,
            warning_count=0,
            missing_required_cells=0,
            total_required_cells=0,
            duplicate_udi_count=0,
            schema_valid=False,
        )
        return ValidationResult(
            run_id=run_id,
            total_records=len(df),
            valid_df=df.iloc[0:0].copy(),
            quarantined_df=quarantined,
            issues=issues,
            missing_summary={},
            duplicate_udi_count=0,
            duplicate_row_count=0,
            schema_valid=False,
            quality_score=score,
            component_scores=components,
        )

    data_cols = [c for c in df.columns if c != "_source_row_number"]
    missing_summary = {col: int(df[col].isna().sum()) for col in data_cols}

    if df.empty:
        issues.append(
            QualityIssue(
                run_id=run_id,
                record_identifier=None,
                source_row_number=None,
                column_name="*",
                issue_category="EMPTY_BATCH",
                severity=IssueSeverity.WARNING,
                description="Input dataset contains headers but zero data rows.",
            )
        )
        score, components = compute_quality_score(0, 0, 1, 0, 0, 0, True)
        return ValidationResult(
            run_id=run_id,
            total_records=0,
            valid_df=df.copy(),
            quarantined_df=df.iloc[0:0].copy(),
            issues=issues,
            missing_summary=missing_summary,
            duplicate_udi_count=0,
            duplicate_row_count=0,
            schema_valid=True,
            quality_score=score,
            component_scores=components,
        )

    # Identify exact duplicate rows for INFO reporting (excluding helper row counter)
    exact_dup_mask = df.duplicated(subset=data_cols, keep="first")
    duplicate_row_count = int(exact_dup_mask.sum())

    numeric_bounds: list[tuple[str, float, float, Optional[float], Optional[float], str]] = [
        (
            "air_temperature_k",
            active_rules.air_temp_critical_min_k,
            active_rules.air_temp_critical_max_k,
            active_rules.air_temp_warning_min_k,
            active_rules.air_temp_warning_max_k,
            "K",
        ),
        (
            "process_temperature_k",
            active_rules.process_temp_critical_min_k,
            active_rules.process_temp_critical_max_k,
            active_rules.process_temp_warning_min_k,
            active_rules.process_temp_warning_max_k,
            "K",
        ),
        (
            "rotational_speed_rpm",
            active_rules.rotational_speed_critical_min_rpm,
            active_rules.rotational_speed_critical_max_rpm,
            active_rules.rotational_speed_warning_min_rpm,
            active_rules.rotational_speed_warning_max_rpm,
            "rpm",
        ),
        (
            "torque_nm",
            active_rules.torque_critical_min_nm,
            active_rules.torque_critical_max_nm,
            None,
            active_rules.torque_warning_max_nm,
            "Nm",
        ),
        (
            "tool_wear_min",
            active_rules.tool_wear_critical_min_min,
            active_rules.tool_wear_critical_max_min,
            None,
            active_rules.tool_wear_warning_max_min,
            "min",
        ),
    ]

    seen_udis: set[int] = set()
    duplicate_udi_count = 0
    missing_required_cells = 0
    total_required_cells = len(df) * len(REQUIRED_RAW_BASE_COLUMNS)

    row_critical_reasons: dict[int, list[str]] = {}
    row_critical_cats: dict[int, list[str]] = {}
    row_has_warning: set[int] = set()

    def record_issue(
        idx: int,
        rec_id: str,
        src_row: int,
        col: str,
        category: str,
        severity: IssueSeverity,
        description: str,
        observed: Any = None,
    ) -> None:
        issues.append(
            QualityIssue(
                run_id=run_id,
                record_identifier=rec_id,
                source_row_number=src_row,
                column_name=col,
                issue_category=category,
                severity=severity,
                description=description,
                observed_value=_format_value(observed),
            )
        )
        if severity == IssueSeverity.CRITICAL:
            row_critical_reasons.setdefault(idx, []).append(f"[{col}] {description}")
            row_critical_cats.setdefault(idx, []).append(category)
        elif severity == IssueSeverity.WARNING:
            row_has_warning.add(idx)

    has_target = "actual_failure" in df.columns
    has_failure_type = "failure_type" in df.columns
    present_flags = [f for f in FAILURE_MODE_FLAGS if f in df.columns]

    for row_idx, row in enumerate(df.itertuples(index=False)):
        row_dict = row._asdict()
        src_row = int(row_dict.get("_source_row_number", row_idx + 1))

        raw_udi = row_dict.get("udi")
        parsed_udi = _parse_exact_int(raw_udi)
        rec_id = str(parsed_udi) if parsed_udi is not None else f"row:{src_row}"

        if exact_dup_mask.iloc[row_idx]:
            record_issue(
                row_idx,
                rec_id,
                src_row,
                "*",
                "DUPLICATE_EXACT_ROW",
                IssueSeverity.INFO,
                "Row is an exact duplicate of an earlier observation in this batch.",
            )

        # 1. UDI validation & duplicate detection
        if _is_missing(raw_udi):
            missing_required_cells += 1
            record_issue(
                row_idx, rec_id, src_row, "udi", "MISSING_VALUE", IssueSeverity.CRITICAL,
                "Required identifier 'udi' is missing.", raw_udi,
            )
        elif parsed_udi is None or parsed_udi <= 0:
            record_issue(
                row_idx, rec_id, src_row, "udi", "INVALID_TYPE", IssueSeverity.CRITICAL,
                "Identifier 'udi' must be a positive integer.", raw_udi,
            )
        elif parsed_udi in seen_udis:
            duplicate_udi_count += 1
            record_issue(
                row_idx, rec_id, src_row, "udi", "DUPLICATE_UDI", IssueSeverity.CRITICAL,
                f"Duplicate UDI {parsed_udi} detected within batch (first occurrence retained).",
                raw_udi,
            )
        else:
            seen_udis.add(parsed_udi)

        # 2. Product ID validation
        raw_pid = row_dict.get("product_id")
        if _is_missing(raw_pid) or not str(raw_pid).strip():
            missing_required_cells += 1
            record_issue(
                row_idx, rec_id, src_row, "product_id", "MISSING_VALUE", IssueSeverity.CRITICAL,
                "Required field 'product_id' is missing or blank.", raw_pid,
            )

        # 3. Product type categorical validation
        raw_type = row_dict.get("product_type")
        if _is_missing(raw_type) or not str(raw_type).strip():
            missing_required_cells += 1
            record_issue(
                row_idx, rec_id, src_row, "product_type", "MISSING_VALUE", IssueSeverity.CRITICAL,
                "Required categorical field 'product_type' is missing.", raw_type,
            )
        else:
            norm_type = str(raw_type).strip().upper()
            if norm_type not in VALID_PRODUCT_TYPES:
                record_issue(
                    row_idx, rec_id, src_row, "product_type", "INVALID_CATEGORY",
                    IssueSeverity.CRITICAL,
                    f"Invalid product_type '{norm_type}'. Expected one of {VALID_PRODUCT_TYPES}.",
                    raw_type,
                )

        # 4. Numeric sensor checks
        parsed_sensors: dict[str, Optional[float]] = {}
        for col, crit_min, crit_max, warn_min, warn_max, unit in numeric_bounds:
            raw_val = row_dict.get(col)
            if _is_missing(raw_val):
                missing_required_cells += 1
                parsed_sensors[col] = None
                record_issue(
                    row_idx, rec_id, src_row, col, "MISSING_VALUE", IssueSeverity.CRITICAL,
                    f"Required sensor measurement '{col}' is missing.", raw_val,
                )
                continue

            val = _parse_finite_float(raw_val)
            parsed_sensors[col] = val
            if val is None:
                record_issue(
                    row_idx, rec_id, src_row, col, "INVALID_TYPE", IssueSeverity.CRITICAL,
                    f"Sensor field '{col}' is not a valid finite number.", raw_val,
                )
                continue

            if val < crit_min or val > crit_max:
                record_issue(
                    row_idx, rec_id, src_row, col, "INVALID_NUMERIC_RANGE", IssueSeverity.CRITICAL,
                    f"{col}={val} {unit} falls outside physically valid range "
                    f"[{crit_min}, {crit_max}] {unit}.",
                    raw_val,
                )
            elif (warn_min is not None and val < warn_min) or (
                warn_max is not None and val > warn_max
            ):
                record_issue(
                    row_idx, rec_id, src_row, col, "UNUSUAL_OBSERVATION", IssueSeverity.WARNING,
                    f"{col}={val} {unit} is outside typical operating range "
                    f"[{warn_min if warn_min is not None else crit_min}, {warn_max}] {unit} "
                    "(retained for analysis).",
                    raw_val,
                )

        # 5. Cross-field physical consistency check (warning only, never auto-dropped)
        air_t = parsed_sensors.get("air_temperature_k")
        proc_t = parsed_sensors.get("process_temperature_k")
        if (
            air_t is not None
            and proc_t is not None
            and proc_t < air_t - active_rules.max_process_below_air_tolerance_k
        ):
            record_issue(
                row_idx, rec_id, src_row, "process_temperature_k", "PHYSICAL_CONSISTENCY",
                IssueSeverity.WARNING,
                f"Process temperature ({proc_t} K) is below air temperature ({air_t} K) "
                f"by more than {active_rules.max_process_below_air_tolerance_k} K.",
                f"proc={proc_t}, air={air_t}",
            )

        # 6. Optional target validation
        parsed_target: Optional[int] = None
        if has_target:
            raw_target = row_dict.get("actual_failure")
            if _is_missing(raw_target):
                if require_target:
                    record_issue(
                        row_idx, rec_id, src_row, "actual_failure", "MISSING_VALUE",
                        IssueSeverity.CRITICAL,
                        "Target column 'actual_failure' is required but missing.", raw_target,
                    )
            else:
                parsed_target = _parse_exact_int(raw_target)
                if parsed_target is None or parsed_target not in VALID_TARGETS:
                    record_issue(
                        row_idx, rec_id, src_row, "actual_failure", "INVALID_TARGET",
                        IssueSeverity.CRITICAL,
                        f"Target value must be in {VALID_TARGETS}, got '{raw_target}'.",
                        raw_target,
                    )

        # 7. Optional failure mode flags validation & UCI quirk documentation
        if present_flags:
            active_flags: list[str] = []
            for flag in present_flags:
                raw_flag = row_dict.get(flag)
                if _is_missing(raw_flag):
                    continue
                parsed_flag = _parse_exact_int(raw_flag)
                if parsed_flag is None or parsed_flag not in (0, 1):
                    record_issue(
                        row_idx, rec_id, src_row, flag, "INVALID_CATEGORY",
                        IssueSeverity.CRITICAL,
                        f"Failure mode flag '{flag}' must be 0 or 1, got '{raw_flag}'.",
                        raw_flag,
                    )
                elif parsed_flag == 1:
                    active_flags.append(flag.upper())

            # Note known UCI AI4I 2020 label anomaly (e.g., RNF=1 with Machine failure=0
            # or Machine failure=1 with no individual flag set) as INFO so we preserve raw labels.
            if parsed_target == 0 and active_flags:
                record_issue(
                    row_idx, rec_id, src_row, "actual_failure", "TARGET_FAILURE_MODE_MISMATCH",
                    IssueSeverity.INFO,
                    f"Source dataset records actual_failure=0 with active flag(s) {active_flags}; "
                    "known UCI AI4I 2020 characteristic (retained as-is).",
                    ",".join(active_flags),
                )
            elif parsed_target == 1 and not active_flags:
                record_issue(
                    row_idx, rec_id, src_row, "actual_failure", "TARGET_FAILURE_MODE_MISMATCH",
                    IssueSeverity.INFO,
                    "Source dataset records actual_failure=1 with no individual failure flag set; "
                    "known UCI AI4I 2020 characteristic (retained as-is).",
                    "no_flag",
                )

        if has_failure_type:
            raw_ft = row_dict.get("failure_type")
            if not _is_missing(raw_ft) and str(raw_ft).strip():
                ft_text = str(raw_ft).strip()
                if ft_text not in VALID_FAILURE_TYPES and not any(
                    part in ("TWF", "HDF", "PWF", "OSF", "RNF") for part in ft_text.split("+")
                ):
                    record_issue(
                        row_idx, rec_id, src_row, "failure_type", "INVALID_CATEGORY",
                        IssueSeverity.WARNING,
                        f"Unexpected failure_type label '{ft_text}'.",
                        ft_text,
                    )

    critical_indices = sorted(row_critical_reasons.keys())
    critical_set = set(critical_indices)
    valid_indices = [i for i in range(len(df)) if i not in critical_set]

    valid_df = df.iloc[valid_indices].copy().reset_index(drop=True)
    if not valid_df.empty:
        valid_df["quality_status"] = [
            "WARNING" if orig_idx in row_has_warning else "VALID" for orig_idx in valid_indices
        ]

    quarantined_df = df.iloc[critical_indices].copy().reset_index(drop=True)
    if not quarantined_df.empty:
        quarantined_df["_quarantine_reasons"] = [
            "; ".join(row_critical_reasons[i]) for i in critical_indices
        ]
        quarantined_df["_quarantine_categories"] = [
            ",".join(sorted(set(row_critical_cats[i]))) for i in critical_indices
        ]
        quarantined_df["_quarantine_run_id"] = run_id
        quarantined_df["_quarantined_at"] = datetime.now(timezone.utc).isoformat()

    warning_count = sum(1 for issue in issues if issue.severity == IssueSeverity.WARNING)
    score, components = compute_quality_score(
        total_records=len(df),
        valid_records=len(valid_df),
        warning_count=warning_count,
        missing_required_cells=missing_required_cells,
        total_required_cells=total_required_cells,
        duplicate_udi_count=duplicate_udi_count,
        schema_valid=True,
    )

    LOGGER.info(
        "Validation run_id=%s total=%d valid=%d quarantined=%d critical_issues=%d "
        "warnings=%d info=%d score=%.2f",
        run_id,
        len(df),
        len(valid_df),
        len(quarantined_df),
        sum(1 for i in issues if i.severity == IssueSeverity.CRITICAL),
        warning_count,
        sum(1 for i in issues if i.severity == IssueSeverity.INFO),
        score,
    )

    return ValidationResult(
        run_id=run_id,
        total_records=len(df),
        valid_df=valid_df,
        quarantined_df=quarantined_df,
        issues=issues,
        missing_summary=missing_summary,
        duplicate_udi_count=duplicate_udi_count,
        duplicate_row_count=duplicate_row_count,
        schema_valid=True,
        quality_score=score,
        component_scores=components,
    )


def write_quarantine_artifacts(
    validation_result: ValidationResult,
    quarantine_dir: Path,
) -> tuple[Optional[Path], Optional[Path]]:
    """Persist rejected records and machine-readable rejection reasons to quarantine/."""
    if validation_result.quarantined_df.empty:
        return None, None

    quarantine_dir.mkdir(parents=True, exist_ok=True)
    csv_path = quarantine_dir / f"quarantine_{validation_result.run_id}.csv"
    json_path = quarantine_dir / f"quarantine_{validation_result.run_id}.json"

    validation_result.quarantined_df.to_csv(csv_path, index=False)

    critical_issues = [
        issue.to_dict()
        for issue in validation_result.issues
        if issue.severity == IssueSeverity.CRITICAL
    ]
    manifest = {
        "run_id": validation_result.run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_quarantined": validation_result.records_rejected,
        "quarantine_csv": str(csv_path.name),
        "critical_issue_count": len(critical_issues),
        "issues": critical_issues,
    }
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info(
        "Quarantined %d invalid records to %s (report: %s)",
        validation_result.records_rejected,
        csv_path,
        json_path,
    )
    return csv_path, json_path
