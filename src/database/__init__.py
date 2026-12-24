"""Database layer supporting MySQL (primary) and SQLite (fallback/testing)."""

from src.database.connection import (
    create_db_engine,
    create_session_factory,
    init_database_schema,
    session_scope,
    verify_connection,
)
from src.database.models import (
    Base,
    DataQualityIssueRecord,
    FactAnomalyScore,
    FactMachineObservation,
    FactPrediction,
    ModelRegistryRecord,
    PipelineRun,
)
from src.database.repository import FactoryGuardRepository

__all__ = [
    "Base",
    "DataQualityIssueRecord",
    "FactAnomalyScore",
    "FactMachineObservation",
    "FactPrediction",
    "FactoryGuardRepository",
    "ModelRegistryRecord",
    "PipelineRun",
    "create_db_engine",
    "create_session_factory",
    "init_database_schema",
    "session_scope",
    "verify_connection",
]
