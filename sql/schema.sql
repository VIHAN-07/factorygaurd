-- =============================================================================
-- FactoryGuard — MySQL Relational Database Schema (InnoDB, utf8mb4)
-- Target DBMS: MySQL 8.0+ (also mirrored in SQLAlchemy ORM for SQLite fallback)
--
-- Data Integrity Notes:
--   * UCI AI4I 2020 is synthetic data; `product_id` is NOT a persistent machine ID.
--   * `ingested_at` records pipeline ingestion time, NOT a physical sensor timestamp.
--   * `udi` is the unique source observation identifier (used for idempotent loading).
-- =============================================================================

CREATE DATABASE IF NOT EXISTS factoryguard
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE factoryguard;

-- 1. Pipeline Execution Audit Table
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id            VARCHAR(64)   NOT NULL,
    source            VARCHAR(255)  NOT NULL,
    is_simulated      BOOLEAN       NOT NULL DEFAULT FALSE,
    mode              VARCHAR(32)   NOT NULL DEFAULT 'incremental',
    started_at        DATETIME      NOT NULL,
    completed_at      DATETIME      NULL,
    status            VARCHAR(24)   NOT NULL,
    records_received  INT           NOT NULL DEFAULT 0,
    records_valid     INT           NOT NULL DEFAULT 0,
    records_inserted  INT           NOT NULL DEFAULT 0,
    records_updated   INT           NOT NULL DEFAULT 0,
    records_rejected  INT           NOT NULL DEFAULT 0,
    quality_score     DECIMAL(5,2)  NULL,
    duration_ms       INT           NULL,
    error_summary     TEXT          NULL,
    PRIMARY KEY (run_id),
    INDEX idx_pipeline_runs_started_at (started_at),
    INDEX idx_pipeline_runs_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 2. Validated Machine-Operation Observations Fact Table
CREATE TABLE IF NOT EXISTS fact_machine_observations (
    observation_id         BIGINT        NOT NULL AUTO_INCREMENT,
    udi                    INT           NOT NULL,
    product_id             VARCHAR(32)   NOT NULL,
    product_type           VARCHAR(1)    NOT NULL,
    air_temperature_k      DOUBLE        NOT NULL,
    process_temperature_k  DOUBLE        NOT NULL,
    rotational_speed_rpm   DOUBLE        NOT NULL,
    torque_nm              DOUBLE        NOT NULL,
    tool_wear_min          DOUBLE        NOT NULL,
    temp_diff_k            DOUBLE        NULL,
    mechanical_power_w     DOUBLE        NULL,
    actual_failure         SMALLINT      NULL,
    failure_type           VARCHAR(64)   NULL,
    batch_id               VARCHAR(64)   NOT NULL,
    quality_status         VARCHAR(16)   NOT NULL DEFAULT 'VALID',
    is_simulated           BOOLEAN       NOT NULL DEFAULT FALSE,
    ingested_at            DATETIME      NOT NULL,
    PRIMARY KEY (observation_id),
    UNIQUE KEY uq_fact_obs_udi (udi),
    CONSTRAINT fk_obs_batch FOREIGN KEY (batch_id) REFERENCES pipeline_runs (run_id),
    CONSTRAINT chk_obs_product_type CHECK (product_type IN ('L', 'M', 'H')),
    CONSTRAINT chk_obs_actual_failure CHECK (actual_failure IS NULL OR actual_failure IN (0, 1)),
    CONSTRAINT chk_obs_rpm_nonneg CHECK (rotational_speed_rpm >= 0),
    CONSTRAINT chk_obs_torque_nonneg CHECK (torque_nm >= 0),
    CONSTRAINT chk_obs_wear_nonneg CHECK (tool_wear_min >= 0),
    INDEX idx_obs_product_type (product_type),
    INDEX idx_obs_actual_failure (actual_failure),
    INDEX idx_obs_batch_id (batch_id),
    INDEX idx_obs_failure_type (failure_type),
    INDEX idx_obs_quality_status (quality_status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 3. Data-Quality Validation Issues Log
CREATE TABLE IF NOT EXISTS data_quality_issues (
    issue_id           BIGINT        NOT NULL AUTO_INCREMENT,
    run_id             VARCHAR(64)   NOT NULL,
    record_identifier  VARCHAR(64)   NULL,
    source_row_number  INT           NULL,
    column_name        VARCHAR(64)   NOT NULL,
    issue_category     VARCHAR(48)   NOT NULL,
    severity           VARCHAR(16)   NOT NULL,
    description        VARCHAR(512)  NOT NULL,
    observed_value     VARCHAR(128)  NULL,
    detected_at        DATETIME      NOT NULL,
    PRIMARY KEY (issue_id),
    CONSTRAINT fk_dq_run FOREIGN KEY (run_id) REFERENCES pipeline_runs (run_id),
    CONSTRAINT chk_dq_severity CHECK (severity IN ('CRITICAL', 'WARNING', 'INFO')),
    INDEX idx_dq_run_id (run_id),
    INDEX idx_dq_severity (severity),
    INDEX idx_dq_category (issue_category),
    INDEX idx_dq_column (column_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 4. Model Registry (Supervised & Unsupervised Artifacts)
CREATE TABLE IF NOT EXISTS model_registry (
    model_version       VARCHAR(64)   NOT NULL,
    model_name          VARCHAR(128)  NOT NULL,
    algorithm           VARCHAR(128)  NOT NULL,
    model_type          VARCHAR(32)   NOT NULL DEFAULT 'classification',
    is_active           BOOLEAN       NOT NULL DEFAULT FALSE,
    training_timestamp  DATETIME      NOT NULL,
    decision_threshold  DOUBLE        NULL,
    metrics_json        TEXT          NOT NULL,
    artifact_location   VARCHAR(512)  NOT NULL,
    feature_version     VARCHAR(32)   NOT NULL,
    notes               TEXT          NULL,
    PRIMARY KEY (model_version),
    CONSTRAINT chk_model_type CHECK (model_type IN ('classification', 'anomaly_detection')),
    INDEX idx_model_active (model_type, is_active)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 5. Supervised Failure Predictions Fact Table
CREATE TABLE IF NOT EXISTS fact_predictions (
    prediction_id         BIGINT       NOT NULL AUTO_INCREMENT,
    observation_id        BIGINT       NOT NULL,
    model_version         VARCHAR(64)  NOT NULL,
    predicted_failure     SMALLINT     NOT NULL,
    failure_probability   DOUBLE       NOT NULL,
    risk_category         VARCHAR(16)  NOT NULL,
    decision_threshold    DOUBLE       NOT NULL,
    prediction_timestamp  DATETIME     NOT NULL,
    PRIMARY KEY (prediction_id),
    UNIQUE KEY uq_pred_obs_model (observation_id, model_version),
    CONSTRAINT fk_pred_obs FOREIGN KEY (observation_id) REFERENCES fact_machine_observations (observation_id),
    CONSTRAINT fk_pred_model FOREIGN KEY (model_version) REFERENCES model_registry (model_version),
    CONSTRAINT chk_pred_failure CHECK (predicted_failure IN (0, 1)),
    CONSTRAINT chk_pred_prob CHECK (failure_probability >= 0.0 AND failure_probability <= 1.0),
    CONSTRAINT chk_pred_risk CHECK (risk_category IN ('Low Risk', 'Medium Risk', 'High Risk')),
    INDEX idx_pred_risk_category (risk_category),
    INDEX idx_pred_model_version (model_version),
    INDEX idx_pred_failure (predicted_failure)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 6. Unsupervised Anomaly Detection Scores (Kept separate from failure probability)
CREATE TABLE IF NOT EXISTS fact_anomaly_scores (
    anomaly_id              BIGINT       NOT NULL AUTO_INCREMENT,
    observation_id          BIGINT       NOT NULL,
    model_version           VARCHAR(64)  NOT NULL,
    is_anomaly              SMALLINT     NOT NULL,
    anomaly_score           DOUBLE       NOT NULL,
    normalized_anomaly_risk DOUBLE       NOT NULL,
    scored_at               DATETIME     NOT NULL,
    PRIMARY KEY (anomaly_id),
    UNIQUE KEY uq_anom_obs_model (observation_id, model_version),
    CONSTRAINT fk_anom_obs FOREIGN KEY (observation_id) REFERENCES fact_machine_observations (observation_id),
    CONSTRAINT fk_anom_model FOREIGN KEY (model_version) REFERENCES model_registry (model_version),
    CONSTRAINT chk_anom_flag CHECK (is_anomaly IN (0, 1)),
    INDEX idx_anom_flag (is_anomaly),
    INDEX idx_anom_model_version (model_version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
