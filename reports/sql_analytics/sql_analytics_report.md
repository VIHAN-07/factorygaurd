# FactoryGuard — Verified SQL Analytics Execution Report

- **Executed (UTC):** 2026-12-23T20:20:10.328194+00:00
- **SQL Dialect:** `sqlite`
- **Queries Verified:** **18 / 18** succeeded

| Query Slug | Description | Rows Returned |
| --- | --- | ---: |
| `01_total_observations` | Total observations processed (official vs simulated) | 1 |
| `02_historical_failure_rate` | Historical machine-failure rate across labelled observations | 1 |
| `03_failure_rate_by_product_type` | Failure rate and ranking by product quality variant | 3 |
| `04_avg_temperature_by_failure` | Average air, process, and delta temperature by failure outcome | 3 |
| `05_avg_torque_by_failure` | Average torque and mechanical power proxy by failure outcome | 3 |
| `06_avg_speed_by_failure` | Average rotational speed by failure outcome and product type | 8 |
| `07_tool_wear_distribution` | Tool-wear bucket distribution and associated failure rate | 6 |
| `08_failure_mode_distribution` | Failure-mode distribution with dense ranking | 14 |
| `09_high_risk_observations` | Top 20 highest-probability predicted observations (active model) | 20 |
| `10_product_variant_comparisons` | Detailed sensor & failure comparison across L/M/H variants | 3 |
| `11_quality_issues_by_batch` | Data-quality issues aggregated by pipeline batch (LEFT JOIN) | 3 |
| `12_pipeline_execution_history` | Pipeline success and failure history with rejection rate | 3 |
| `13_prediction_distribution` | Risk-category distribution for active classification model | 3 |
| `14_false_positive_analysis` | False-positive inspection (predicted failure, actual=0) | 4 |
| `15_false_negative_analysis` | False-negative inspection (predicted no failure, actual=1) | 25 |
| `16_model_performance_history` | Registered models and recorded metadata history | 2 |
| `17_anomaly_vs_failure_crosscheck` | Unsupervised anomaly flags cross-tabulated with actual failure | 6 |
| `18_high_wear_product_types_having` | Product types with elevated average torque & wear failure count | 11 |
