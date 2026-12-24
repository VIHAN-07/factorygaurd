"""SQLAlchemy 2.0 ORM schema mirroring sql/schema.sql for MySQL and SQLite."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# SQLite only auto-increments INTEGER PRIMARY KEY (not BIGINT).
PKBigInt = Integer().with_variant(BigInteger(), "mysql")


class Base(DeclarativeBase):
    """Declarative base for all FactoryGuard ORM entities."""


class PipelineRun(Base):
    """Audit record for a single ETL pipeline execution."""

    __tablename__ = "pipeline_runs"
    __table_args__ = (
        Index("idx_pipeline_runs_started_at", "started_at"),
        Index("idx_pipeline_runs_status", "status"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(255), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, default="incremental")
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    records_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_valid: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_inserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    records_rejected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    quality_score: Mapped[Optional[float]] = mapped_column(Numeric(5, 2), nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    observations: Mapped[list["FactMachineObservation"]] = relationship(
        back_populates="batch"
    )
    quality_issues: Mapped[list["DataQualityIssueRecord"]] = relationship(
        back_populates="pipeline_run"
    )


class FactMachineObservation(Base):
    """Validated machine-operation observation (UDI is unique source identifier)."""

    __tablename__ = "fact_machine_observations"
    __table_args__ = (
        UniqueConstraint("udi", name="uq_fact_obs_udi"),
        CheckConstraint("product_type IN ('L', 'M', 'H')", name="chk_obs_product_type"),
        CheckConstraint(
            "actual_failure IS NULL OR actual_failure IN (0, 1)",
            name="chk_obs_actual_failure",
        ),
        CheckConstraint("rotational_speed_rpm >= 0", name="chk_obs_rpm_nonneg"),
        CheckConstraint("torque_nm >= 0", name="chk_obs_torque_nonneg"),
        CheckConstraint("tool_wear_min >= 0", name="chk_obs_wear_nonneg"),
        Index("idx_obs_product_type", "product_type"),
        Index("idx_obs_actual_failure", "actual_failure"),
        Index("idx_obs_batch_id", "batch_id"),
        Index("idx_obs_failure_type", "failure_type"),
        Index("idx_obs_quality_status", "quality_status"),
    )

    observation_id: Mapped[int] = mapped_column(
        PKBigInt, primary_key=True, autoincrement=True
    )
    udi: Mapped[int] = mapped_column(Integer, nullable=False)
    product_id: Mapped[str] = mapped_column(String(32), nullable=False)
    product_type: Mapped[str] = mapped_column(String(1), nullable=False)
    air_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    process_temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    rotational_speed_rpm: Mapped[float] = mapped_column(Float, nullable=False)
    torque_nm: Mapped[float] = mapped_column(Float, nullable=False)
    tool_wear_min: Mapped[float] = mapped_column(Float, nullable=False)
    temp_diff_k: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mechanical_power_w: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    actual_failure: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    failure_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    batch_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.run_id"), nullable=False
    )
    quality_status: Mapped[str] = mapped_column(String(16), nullable=False, default="VALID")
    is_simulated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ingested_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    batch: Mapped["PipelineRun"] = relationship(back_populates="observations")
    predictions: Mapped[list["FactPrediction"]] = relationship(back_populates="observation")
    anomaly_scores: Mapped[list["FactAnomalyScore"]] = relationship(
        back_populates="observation"
    )


class DataQualityIssueRecord(Base):
    """Individual validation finding linked to a pipeline run."""

    __tablename__ = "data_quality_issues"
    __table_args__ = (
        CheckConstraint(
            "severity IN ('CRITICAL', 'WARNING', 'INFO')", name="chk_dq_severity"
        ),
        Index("idx_dq_run_id", "run_id"),
        Index("idx_dq_severity", "severity"),
        Index("idx_dq_category", "issue_category"),
        Index("idx_dq_column", "column_name"),
    )

    issue_id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("pipeline_runs.run_id"), nullable=False
    )
    record_identifier: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source_row_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    column_name: Mapped[str] = mapped_column(String(64), nullable=False)
    issue_category: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    description: Mapped[str] = mapped_column(String(512), nullable=False)
    observed_value: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    pipeline_run: Mapped["PipelineRun"] = relationship(back_populates="quality_issues")


class ModelRegistryRecord(Base):
    """Versioned registry for supervised classifiers and anomaly detectors."""

    __tablename__ = "model_registry"
    __table_args__ = (
        CheckConstraint(
            "model_type IN ('classification', 'anomaly_detection')",
            name="chk_model_type",
        ),
        Index("idx_model_active", "model_type", "is_active"),
    )

    model_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(128), nullable=False)
    model_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default="classification"
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    training_timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    decision_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_location: Mapped[str] = mapped_column(String(512), nullable=False)
    feature_version: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    predictions: Mapped[list["FactPrediction"]] = relationship(back_populates="model")
    anomaly_scores: Mapped[list["FactAnomalyScore"]] = relationship(back_populates="model")


class FactPrediction(Base):
    """Supervised failure-prediction score linked to an observation and model version."""

    __tablename__ = "fact_predictions"
    __table_args__ = (
        UniqueConstraint("observation_id", "model_version", name="uq_pred_obs_model"),
        CheckConstraint("predicted_failure IN (0, 1)", name="chk_pred_failure"),
        CheckConstraint(
            "failure_probability >= 0.0 AND failure_probability <= 1.0",
            name="chk_pred_prob",
        ),
        CheckConstraint(
            "risk_category IN ('Low Risk', 'Medium Risk', 'High Risk')",
            name="chk_pred_risk",
        ),
        Index("idx_pred_risk_category", "risk_category"),
        Index("idx_pred_model_version", "model_version"),
        Index("idx_pred_failure", "predicted_failure"),
    )

    prediction_id: Mapped[int] = mapped_column(
        PKBigInt, primary_key=True, autoincrement=True
    )
    observation_id: Mapped[int] = mapped_column(
        PKBigInt,
        ForeignKey("fact_machine_observations.observation_id"),
        nullable=False,
    )
    model_version: Mapped[str] = mapped_column(
        String(64), ForeignKey("model_registry.model_version"), nullable=False
    )
    predicted_failure: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    failure_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    prediction_timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    observation: Mapped["FactMachineObservation"] = relationship(
        back_populates="predictions"
    )
    model: Mapped["ModelRegistryRecord"] = relationship(back_populates="predictions")


class FactAnomalyScore(Base):
    """Unsupervised anomaly-detection score (distinct from failure probability)."""

    __tablename__ = "fact_anomaly_scores"
    __table_args__ = (
        UniqueConstraint("observation_id", "model_version", name="uq_anom_obs_model"),
        CheckConstraint("is_anomaly IN (0, 1)", name="chk_anom_flag"),
        Index("idx_anom_flag", "is_anomaly"),
        Index("idx_anom_model_version", "model_version"),
    )

    anomaly_id: Mapped[int] = mapped_column(PKBigInt, primary_key=True, autoincrement=True)
    observation_id: Mapped[int] = mapped_column(
        PKBigInt,
        ForeignKey("fact_machine_observations.observation_id"),
        nullable=False,
    )
    model_version: Mapped[str] = mapped_column(
        String(64), ForeignKey("model_registry.model_version"), nullable=False
    )
    is_anomaly: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    normalized_anomaly_risk: Mapped[float] = mapped_column(Float, nullable=False)
    scored_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    observation: Mapped["FactMachineObservation"] = relationship(
        back_populates="anomaly_scores"
    )
    model: Mapped["ModelRegistryRecord"] = relationship(back_populates="anomaly_scores")
