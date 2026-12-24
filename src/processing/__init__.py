"""Data profiling, validation, quarantine, cleaning, and feature engineering package."""

from src.processing.clean import clean_observations, resolve_failure_type
from src.processing.features import (
    DERIVED_FEATURE_COLUMNS,
    RAW_MODEL_NUMERIC_FEATURES,
    engineer_features,
)
from src.processing.quality_report import build_quality_summary, save_quality_report
from src.processing.validate import (
    IssueSeverity,
    QualityIssue,
    ValidationResult,
    validate_dataframe,
    write_quarantine_artifacts,
)

__all__ = [
    "DERIVED_FEATURE_COLUMNS",
    "IssueSeverity",
    "QualityIssue",
    "RAW_MODEL_NUMERIC_FEATURES",
    "ValidationResult",
    "build_quality_summary",
    "clean_observations",
    "engineer_features",
    "resolve_failure_type",
    "save_quality_report",
    "validate_dataframe",
    "write_quarantine_artifacts",
]
