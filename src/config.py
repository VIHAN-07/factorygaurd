"""Centralised configuration for FactoryGuard.

All filesystem paths, database connection settings, validation thresholds,
and machine-learning hyperparameters live here so business logic modules
never embed magic numbers or hardcoded credentials.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

# Load .env once at import time without overriding real process env vars.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

# Dataset provenance constants
UCI_DATASET_ID: Final[int] = 601
UCI_DATASET_NAME: Final[str] = "AI4I 2020 Predictive Maintenance Dataset"
UCI_DATASET_URL: Final[str] = (
    "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
)
UCI_FALLBACK_CSV_URL: Final[str] = (
    "https://archive.ics.uci.edu/static/public/601/data.csv"
)

# Schema / feature versioning
FEATURE_VERSION: Final[str] = "v1.0.0"
REQUIRED_RAW_BASE_COLUMNS: Final[tuple[str, ...]] = (
    "udi",
    "product_id",
    "product_type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
VALID_PRODUCT_TYPES: Final[tuple[str, ...]] = ("L", "M", "H")
VALID_TARGETS: Final[tuple[int, ...]] = (0, 1)
FAILURE_MODE_FLAGS: Final[tuple[str, ...]] = ("twf", "hdf", "pwf", "osf", "rnf")
VALID_FAILURE_TYPES: Final[tuple[str, ...]] = (
    "No Failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "Multiple Failure",
)

# Data-quality score weighting constants
QUALITY_WARNING_PENALTY_FACTOR: Final[float] = 0.25
QUALITY_MAX_WARNING_PENALTY: Final[float] = 15.0


@dataclass(frozen=True)
class ValidationRules:
    """Configurable domain validation boundaries for sensor observations.

    Critical thresholds mark physically impossible or corrupt measurements
    that cause a record to be quarantined. Warning thresholds flag unusual
    but potentially valid operating states that are retained for analysis.
    """

    air_temp_critical_min_k: float = 200.0
    air_temp_critical_max_k: float = 500.0
    air_temp_warning_min_k: float = 285.0
    air_temp_warning_max_k: float = 315.0

    process_temp_critical_min_k: float = 200.0
    process_temp_critical_max_k: float = 600.0
    process_temp_warning_min_k: float = 295.0
    process_temp_warning_max_k: float = 325.0

    rotational_speed_critical_min_rpm: float = 0.0
    rotational_speed_critical_max_rpm: float = 10000.0
    rotational_speed_warning_min_rpm: float = 900.0
    rotational_speed_warning_max_rpm: float = 3200.0

    torque_critical_min_nm: float = 0.0
    torque_critical_max_nm: float = 500.0
    torque_warning_max_nm: float = 85.0

    tool_wear_critical_min_min: float = 0.0
    tool_wear_critical_max_min: float = 1000.0
    tool_wear_warning_max_min: float = 260.0

    # Physical consistency warning: process temp is normally >= air temp in machining
    max_process_below_air_tolerance_k: float = 2.0


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations derived from PROJECT_ROOT."""

    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    quarantine_dir: Path = PROJECT_ROOT / "data" / "quarantine"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    eda_reports_dir: Path = PROJECT_ROOT / "reports" / "eda"
    quality_reports_dir: Path = PROJECT_ROOT / "reports" / "data_quality"
    ml_reports_dir: Path = PROJECT_ROOT / "reports" / "model_evaluation"
    sql_reports_dir: Path = PROJECT_ROOT / "reports" / "sql_analytics"
    sql_dir: Path = PROJECT_ROOT / "sql"
    logs_dir: Path = PROJECT_ROOT / "logs"

    @property
    def raw_dataset_path(self) -> Path:
        return self.raw_dir / "ai4i2020.csv"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not already exist."""
        for directory in (
            self.raw_dir,
            self.processed_dir,
            self.quarantine_dir,
            self.models_dir,
            self.eda_reports_dir,
            self.quality_reports_dir,
            self.ml_reports_dir,
            self.sql_reports_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DatabaseConfig:
    """Database backend settings supporting MySQL (primary) and SQLite (fallback)."""

    dialect: str = field(
        default_factory=lambda: os.getenv("FACTORYGUARD_DB_DIALECT", "sqlite").strip().lower()
    )
    explicit_url: str = field(
        default_factory=lambda: os.getenv("FACTORYGUARD_DATABASE_URL", "").strip()
    )
    sqlite_path: str = field(
        default_factory=lambda: os.getenv("FACTORYGUARD_SQLITE_PATH", "data/factoryguard.db").strip()
    )
    mysql_host: str = field(default_factory=lambda: os.getenv("MYSQL_HOST", "127.0.0.1").strip())
    mysql_port: int = field(default_factory=lambda: int(os.getenv("MYSQL_PORT", "3306")))
    mysql_user: str = field(default_factory=lambda: os.getenv("MYSQL_USER", "root").strip())
    mysql_password: str = field(default_factory=lambda: os.getenv("MYSQL_PASSWORD", ""))
    mysql_database: str = field(
        default_factory=lambda: os.getenv("MYSQL_DATABASE", "factoryguard").strip()
    )

    def build_url(self) -> str:
        """Construct the SQLAlchemy connection URL without logging credentials."""
        if self.explicit_url:
            return self.explicit_url

        if self.dialect == "mysql":
            from urllib.parse import quote_plus

            user = quote_plus(self.mysql_user)
            password = quote_plus(self.mysql_password)
            auth = f"{user}:{password}" if self.mysql_password else user
            return (
                f"mysql+pymysql://{auth}@{self.mysql_host}:{self.mysql_port}"
                f"/{self.mysql_database}?charset=utf8mb4"
            )

        if self.dialect == "sqlite":
            raw_path = Path(self.sqlite_path)
            if not raw_path.is_absolute():
                raw_path = PROJECT_ROOT / raw_path
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{raw_path.as_posix()}"

        raise ValueError(
            f"Unsupported FACTORYGUARD_DB_DIALECT='{self.dialect}'. Expected 'mysql' or 'sqlite'."
        )


@dataclass(frozen=True)
class MLConfig:
    """Reproducible training, evaluation, and anomaly-detection settings."""

    random_seed: int = field(
        default_factory=lambda: int(os.getenv("FACTORYGUARD_RANDOM_SEED", "42"))
    )
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    cv_folds: int = 5
    anomaly_contamination: float = field(
        default_factory=lambda: float(os.getenv("FACTORYGUARD_ANOMALY_CONTAMINATION", "0.035"))
    )
    # Operational objective weight for F-beta threshold tuning on validation set
    # beta=2.0 emphasises recall (catching costly missed failures) while controlling false alarms
    threshold_f_beta: float = 2.0
    medium_risk_ratio: float = 0.50
    min_medium_risk_threshold: float = 0.15
    default_decision_threshold: float = 0.50
    bootstrap_iterations: int = 500


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for FactoryGuard."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    validation: ValidationRules = field(default_factory=ValidationRules)
    ml: MLConfig = field(default_factory=MLConfig)
    log_level: str = field(
        default_factory=lambda: os.getenv("FACTORYGUARD_LOG_LEVEL", "INFO").strip().upper()
    )


def mask_database_url(url: str) -> str:
    """Redact any password embedded in a database URL before logging."""
    return re.sub(r"(://[^:/?#\s]+:)([^@/?#\s]+)(@)", r"\1***\3", url)


def load_config() -> AppConfig:
    """Load current runtime configuration from environment variables."""
    cfg = AppConfig()
    cfg.paths.ensure_directories()
    return cfg
