"""Data ingestion package for FactoryGuard."""

from src.ingestion.ingest import IngestionResult, ingest_csv, normalize_column_name

__all__ = ["IngestionResult", "ingest_csv", "normalize_column_name"]
