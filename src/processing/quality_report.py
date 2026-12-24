"""Data-quality report generation (JSON + Markdown summaries per run)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import QUALITY_MAX_WARNING_PENALTY, QUALITY_WARNING_PENALTY_FACTOR
from src.logging_config import get_logger
from src.processing.validate import IssueSeverity, ValidationResult

LOGGER = get_logger("processing.quality_report")


def build_quality_summary(
    validation_result: ValidationResult,
    source: str,
    is_simulated: bool = False,
) -> dict[str, Any]:
    """Assemble a serialisable summary payload for a single validation run."""
    severity_counts = Counter(issue.severity.value for issue in validation_result.issues)
    category_counts = Counter(issue.issue_category for issue in validation_result.issues)
    column_counts = Counter(issue.column_name for issue in validation_result.issues)

    return {
        "run_id": validation_result.run_id,
        "source": source,
        "is_simulated": is_simulated,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_valid": validation_result.schema_valid,
        "total_records": validation_result.total_records,
        "records_valid": validation_result.records_valid,
        "records_rejected": validation_result.records_rejected,
        "duplicate_udi_count": validation_result.duplicate_udi_count,
        "duplicate_row_count": validation_result.duplicate_row_count,
        "quality_score": validation_result.quality_score,
        "scoring_formula": (
            f"clamp((valid_records / total_records) * 100 - "
            f"min({QUALITY_MAX_WARNING_PENALTY}, (warning_count / total_records) * 100 * "
            f"{QUALITY_WARNING_PENALTY_FACTOR}), 0, 100)"
        ),
        "component_scores": validation_result.component_scores,
        "severity_counts": {
            IssueSeverity.CRITICAL.value: severity_counts.get(IssueSeverity.CRITICAL.value, 0),
            IssueSeverity.WARNING.value: severity_counts.get(IssueSeverity.WARNING.value, 0),
            IssueSeverity.INFO.value: severity_counts.get(IssueSeverity.INFO.value, 0),
        },
        "issues_by_category": dict(category_counts.most_common()),
        "issues_by_column": dict(column_counts.most_common()),
        "missing_values_by_column": validation_result.missing_summary,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Data Quality Report — `{summary['run_id']}`",
        "",
        f"- **Source:** `{summary['source']}`"
        + (" *(SIMULATED DEMO BATCH)*" if summary["is_simulated"] else ""),
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Schema Valid:** `{summary['schema_valid']}`",
        f"- **Overall Data Quality Score:** **{summary['quality_score']:.2f} / 100**",
        "",
        "## Scoring Formula",
        "",
        f"`{summary['scoring_formula']}`",
        "",
        "## Summary Counts",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Records Received | {summary['total_records']} |",
        f"| Records Valid (Retained) | {summary['records_valid']} |",
        f"| Records Rejected (Quarantined) | {summary['records_rejected']} |",
        f"| Duplicate UDI Count | {summary['duplicate_udi_count']} |",
        f"| Exact Duplicate Rows | {summary['duplicate_row_count']} |",
        f"| Critical Issues | {summary['severity_counts']['CRITICAL']} |",
        f"| Warning Issues | {summary['severity_counts']['WARNING']} |",
        f"| Informational Notes | {summary['severity_counts']['INFO']} |",
        "",
        "## Component Scores",
        "",
        "| Component | Score |",
        "| --- | ---: |",
    ]
    for key, val in summary["component_scores"].items():
        lines.append(f"| {key} | {val:.2f} |")

    if summary["issues_by_category"]:
        lines.extend(["", "## Issues by Category", "", "| Category | Count |", "| --- | ---: |"])
        for cat, cnt in summary["issues_by_category"].items():
            lines.append(f"| {cat} | {cnt} |")

    if summary["issues_by_column"]:
        lines.extend(["", "## Issues by Column", "", "| Column | Count |", "| --- | ---: |"])
        for col, cnt in summary["issues_by_column"].items():
            lines.append(f"| {col} | {cnt} |")

    if summary["missing_values_by_column"]:
        lines.extend(["", "## Missing Values by Column", "", "| Column | Null Count |", "| --- | ---: |"])
        for col, cnt in summary["missing_values_by_column"].items():
            lines.append(f"| {col} | {cnt} |")

    lines.append("")
    return "\n".join(lines)


def save_quality_report(
    validation_result: ValidationResult,
    output_dir: Path,
    source: str,
    is_simulated: bool = False,
) -> tuple[Path, Path]:
    """Save JSON and Markdown data-quality reports and refresh latest pointer."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_quality_summary(validation_result, source=source, is_simulated=is_simulated)

    json_path = output_dir / f"quality_{validation_result.run_id}.json"
    md_path = output_dir / f"quality_{validation_result.run_id}.md"
    latest_path = output_dir / "latest_quality_report.json"

    serialized = json.dumps(summary, indent=2)
    json_path.write_text(serialized, encoding="utf-8")
    md_path.write_text(_render_markdown(summary), encoding="utf-8")
    latest_path.write_text(serialized, encoding="utf-8")

    LOGGER.info("Saved data-quality report to %s and %s", json_path, md_path)
    return json_path, md_path
