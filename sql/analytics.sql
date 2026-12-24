-- =============================================================================
-- FactoryGuard — Analytical SQL Query Library (18 Executable Queries)
--
-- Dialect compatibility:
--   Written in portable ANSI SQL (compatible with MySQL 8.0+ and SQLite 3.25+).
--   Uses INNER JOIN, LEFT JOIN, GROUP BY, HAVING, CTEs (WITH), CASE expressions,
--   and window functions (ROW_NUMBER, RANK, DENSE_RANK).
--   Note: SQLite treats integer division carefully, so ratios multiply by 100.0
--   explicitly for floating-point precision in both MySQL and SQLite.
-- =============================================================================

-- @query: 01_total_observations | Total observations processed (official vs simulated)
SELECT
    COUNT(*) AS total_observations,
    SUM(CASE WHEN is_simulated = 0 THEN 1 ELSE 0 END) AS official_dataset_rows,
    SUM(CASE WHEN is_simulated = 1 THEN 1 ELSE 0 END) AS simulated_batch_rows,
    SUM(CASE WHEN actual_failure IS NOT NULL THEN 1 ELSE 0 END) AS labelled_rows,
    SUM(CASE WHEN actual_failure IS NULL THEN 1 ELSE 0 END) AS unlabelled_rows
FROM fact_machine_observations;

-- @query: 02_historical_failure_rate | Historical machine-failure rate across labelled observations
SELECT
    COUNT(*) AS labelled_observations,
    SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS total_failures,
    SUM(CASE WHEN actual_failure = 0 THEN 1 ELSE 0 END) AS non_failures,
    ROUND(100.0 * SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 3) AS failure_rate_pct
FROM fact_machine_observations
WHERE actual_failure IS NOT NULL;

-- @query: 03_failure_rate_by_product_type | Failure rate and ranking by product quality variant
WITH type_stats AS (
    SELECT
        product_type,
        COUNT(*) AS observations,
        SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS failures,
        ROUND(100.0 * SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 3) AS failure_rate_pct
    FROM fact_machine_observations
    WHERE actual_failure IS NOT NULL
    GROUP BY product_type
)
SELECT
    product_type,
    observations,
    failures,
    failure_rate_pct,
    RANK() OVER (ORDER BY failure_rate_pct DESC) AS failure_rate_rank
FROM type_stats
ORDER BY failure_rate_pct DESC;

-- @query: 04_avg_temperature_by_failure | Average air, process, and delta temperature by failure outcome
SELECT
    CASE actual_failure
        WHEN 1 THEN 'Failure'
        WHEN 0 THEN 'No Failure'
        ELSE 'Unlabelled'
    END AS outcome_label,
    COUNT(*) AS observations,
    ROUND(AVG(air_temperature_k), 2) AS avg_air_temp_k,
    ROUND(AVG(process_temperature_k), 2) AS avg_process_temp_k,
    ROUND(AVG(process_temperature_k - air_temperature_k), 2) AS avg_temp_diff_k,
    ROUND(MIN(process_temperature_k - air_temperature_k), 2) AS min_temp_diff_k,
    ROUND(MAX(process_temperature_k - air_temperature_k), 2) AS max_temp_diff_k
FROM fact_machine_observations
GROUP BY actual_failure
ORDER BY actual_failure DESC;

-- @query: 05_avg_torque_by_failure | Average torque and mechanical power proxy by failure outcome
SELECT
    CASE actual_failure
        WHEN 1 THEN 'Failure'
        WHEN 0 THEN 'No Failure'
        ELSE 'Unlabelled'
    END AS outcome_label,
    COUNT(*) AS observations,
    ROUND(AVG(torque_nm), 2) AS avg_torque_nm,
    ROUND(MIN(torque_nm), 2) AS min_torque_nm,
    ROUND(MAX(torque_nm), 2) AS max_torque_nm,
    ROUND(AVG(mechanical_power_w), 2) AS avg_mechanical_power_w
FROM fact_machine_observations
GROUP BY actual_failure
ORDER BY actual_failure DESC;

-- @query: 06_avg_speed_by_failure | Average rotational speed by failure outcome and product type
SELECT
    product_type,
    CASE actual_failure
        WHEN 1 THEN 'Failure'
        WHEN 0 THEN 'No Failure'
        ELSE 'Unlabelled'
    END AS outcome_label,
    COUNT(*) AS observations,
    ROUND(AVG(rotational_speed_rpm), 1) AS avg_rpm,
    ROUND(MIN(rotational_speed_rpm), 1) AS min_rpm,
    ROUND(MAX(rotational_speed_rpm), 1) AS max_rpm
FROM fact_machine_observations
GROUP BY product_type, actual_failure
ORDER BY product_type, actual_failure DESC;

-- @query: 07_tool_wear_distribution | Tool-wear bucket distribution and associated failure rate
WITH wear_buckets AS (
    SELECT
        CASE
            WHEN tool_wear_min < 50 THEN '01: 0-49 min'
            WHEN tool_wear_min < 100 THEN '02: 50-99 min'
            WHEN tool_wear_min < 150 THEN '03: 100-149 min'
            WHEN tool_wear_min < 200 THEN '04: 150-199 min'
            WHEN tool_wear_min < 250 THEN '05: 200-249 min'
            ELSE '06: 250+ min'
        END AS tool_wear_bucket,
        actual_failure,
        torque_nm
    FROM fact_machine_observations
)
SELECT
    tool_wear_bucket,
    COUNT(*) AS observations,
    SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS failures,
    ROUND(100.0 * SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS failure_rate_pct,
    ROUND(AVG(torque_nm), 2) AS avg_torque_nm
FROM wear_buckets
GROUP BY tool_wear_bucket
ORDER BY tool_wear_bucket;

-- @query: 08_failure_mode_distribution | Failure-mode distribution with dense ranking
WITH mode_counts AS (
    SELECT
        COALESCE(failure_type, 'Unlabelled') AS failure_mode,
        COUNT(*) AS observations
    FROM fact_machine_observations
    GROUP BY COALESCE(failure_type, 'Unlabelled')
)
SELECT
    failure_mode,
    observations,
    ROUND(100.0 * observations / NULLIF(SUM(observations) OVER (), 0), 3) AS share_pct,
    DENSE_RANK() OVER (ORDER BY observations DESC) AS frequency_rank
FROM mode_counts
ORDER BY observations DESC;

-- @query: 09_high_risk_observations | Top 20 highest-probability predicted observations (active model)
WITH ranked_preds AS (
    SELECT
        o.udi,
        o.product_id,
        o.product_type,
        o.rotational_speed_rpm,
        o.torque_nm,
        o.tool_wear_min,
        o.actual_failure,
        o.failure_type,
        p.model_version,
        ROUND(p.failure_probability, 4) AS failure_probability,
        p.risk_category,
        ROW_NUMBER() OVER (ORDER BY p.failure_probability DESC, o.udi ASC) AS risk_rank
    FROM fact_predictions p
    INNER JOIN fact_machine_observations o ON p.observation_id = o.observation_id
    INNER JOIN model_registry m ON p.model_version = m.model_version
    WHERE m.is_active = 1 AND m.model_type = 'classification'
)
SELECT *
FROM ranked_preds
WHERE risk_rank <= 20
ORDER BY risk_rank;

-- @query: 10_product_variant_comparisons | Detailed sensor & failure comparison across L/M/H variants
SELECT
    product_type,
    COUNT(*) AS observations,
    ROUND(AVG(air_temperature_k), 2) AS avg_air_temp_k,
    ROUND(AVG(process_temperature_k), 2) AS avg_process_temp_k,
    ROUND(AVG(rotational_speed_rpm), 1) AS avg_rpm,
    ROUND(AVG(torque_nm), 2) AS avg_torque_nm,
    ROUND(AVG(tool_wear_min), 1) AS avg_tool_wear_min,
    ROUND(AVG(mechanical_power_w), 1) AS avg_power_w,
    SUM(CASE WHEN actual_failure = 1 THEN 1 ELSE 0 END) AS total_failures
FROM fact_machine_observations
GROUP BY product_type
HAVING COUNT(*) >= 10
ORDER BY observations DESC;

-- @query: 11_quality_issues_by_batch | Data-quality issues aggregated by pipeline batch (LEFT JOIN)
SELECT
    r.run_id,
    r.source,
    r.is_simulated,
    r.status,
    r.quality_score,
    COUNT(q.issue_id) AS total_issues,
    SUM(CASE WHEN q.severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_issues,
    SUM(CASE WHEN q.severity = 'WARNING' THEN 1 ELSE 0 END) AS warning_issues,
    SUM(CASE WHEN q.severity = 'INFO' THEN 1 ELSE 0 END) AS info_issues
FROM pipeline_runs r
LEFT JOIN data_quality_issues q ON r.run_id = q.run_id
GROUP BY r.run_id, r.source, r.is_simulated, r.status, r.quality_score, r.started_at
ORDER BY r.started_at DESC;

-- @query: 12_pipeline_execution_history | Pipeline success and failure history with rejection rate
SELECT
    run_id,
    source,
    mode,
    status,
    is_simulated,
    started_at,
    completed_at,
    records_received,
    records_valid,
    records_inserted,
    records_rejected,
    ROUND(100.0 * records_rejected / NULLIF(records_received, 0), 2) AS rejection_rate_pct,
    quality_score,
    duration_ms
FROM pipeline_runs
ORDER BY started_at DESC;

-- @query: 13_prediction_distribution | Risk-category distribution for active classification model
SELECT
    p.model_version,
    p.risk_category,
    COUNT(*) AS observations,
    ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (PARTITION BY p.model_version), 0), 2) AS pct_of_model_preds,
    ROUND(AVG(p.failure_probability), 4) AS avg_failure_probability,
    SUM(CASE WHEN o.actual_failure = 1 THEN 1 ELSE 0 END) AS actual_failures_in_tier
FROM fact_predictions p
INNER JOIN fact_machine_observations o ON p.observation_id = o.observation_id
INNER JOIN model_registry m ON p.model_version = m.model_version
WHERE m.is_active = 1 AND m.model_type = 'classification'
GROUP BY p.model_version, p.risk_category
ORDER BY avg_failure_probability DESC;

-- @query: 14_false_positive_analysis | False-positive inspection (predicted failure, actual=0)
SELECT
    o.udi,
    o.product_id,
    o.product_type,
    o.rotational_speed_rpm,
    o.torque_nm,
    o.tool_wear_min,
    ROUND(o.process_temperature_k - o.air_temperature_k, 2) AS temp_diff_k,
    ROUND(p.failure_probability, 4) AS failure_probability,
    p.risk_category,
    o.quality_status
FROM fact_predictions p
INNER JOIN fact_machine_observations o ON p.observation_id = o.observation_id
INNER JOIN model_registry m ON p.model_version = m.model_version
WHERE m.is_active = 1
  AND m.model_type = 'classification'
  AND p.predicted_failure = 1
  AND o.actual_failure = 0
ORDER BY p.failure_probability DESC
LIMIT 25;

-- @query: 15_false_negative_analysis | False-negative inspection (predicted no failure, actual=1)
SELECT
    o.udi,
    o.product_id,
    o.product_type,
    o.rotational_speed_rpm,
    o.torque_nm,
    o.tool_wear_min,
    ROUND(o.process_temperature_k - o.air_temperature_k, 2) AS temp_diff_k,
    o.failure_type,
    ROUND(p.failure_probability, 4) AS failure_probability,
    p.risk_category
FROM fact_predictions p
INNER JOIN fact_machine_observations o ON p.observation_id = o.observation_id
INNER JOIN model_registry m ON p.model_version = m.model_version
WHERE m.is_active = 1
  AND m.model_type = 'classification'
  AND p.predicted_failure = 0
  AND o.actual_failure = 1
ORDER BY p.failure_probability ASC
LIMIT 25;

-- @query: 16_model_performance_history | Registered models and recorded metadata history
SELECT
    model_version,
    model_name,
    algorithm,
    model_type,
    is_active,
    feature_version,
    ROUND(decision_threshold, 4) AS decision_threshold,
    training_timestamp,
    artifact_location
FROM model_registry
ORDER BY model_type, training_timestamp DESC;

-- @query: 17_anomaly_vs_failure_crosscheck | Unsupervised anomaly flags cross-tabulated with actual failure
SELECT
    CASE a.is_anomaly WHEN 1 THEN 'Anomaly' ELSE 'Normal' END AS anomaly_status,
    CASE o.actual_failure
        WHEN 1 THEN 'Confirmed Failure'
        WHEN 0 THEN 'No Failure'
        ELSE 'Unlabelled'
    END AS historical_outcome,
    COUNT(*) AS observations,
    ROUND(AVG(a.normalized_anomaly_risk), 2) AS avg_anomaly_risk_idx
FROM fact_anomaly_scores a
INNER JOIN fact_machine_observations o ON a.observation_id = o.observation_id
INNER JOIN model_registry m ON a.model_version = m.model_version
WHERE m.is_active = 1 AND m.model_type = 'anomaly_detection'
GROUP BY a.is_anomaly, o.actual_failure
ORDER BY a.is_anomaly DESC, o.actual_failure DESC;

-- @query: 18_high_wear_product_types_having | Product types with elevated average torque & wear failure count
SELECT
    o.product_type,
    o.failure_type,
    COUNT(*) AS occurrence_count,
    ROUND(AVG(o.tool_wear_min), 1) AS avg_tool_wear_min,
    ROUND(AVG(o.torque_nm), 2) AS avg_torque_nm
FROM fact_machine_observations o
WHERE o.actual_failure = 1
GROUP BY o.product_type, o.failure_type
HAVING COUNT(*) >= 5
ORDER BY occurrence_count DESC;
