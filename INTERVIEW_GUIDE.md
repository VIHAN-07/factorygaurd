# FactoryGuard — Technical Interview Guide

> Every number, design decision, file path, and answer in this guide reflects the **actual verified FactoryGuard implementation** on the official UCI AI4I 2020 dataset (`10,000` observations, `339` failures).

---

## 1. 60-Second Project Introduction

> "FactoryGuard is an end-to-end industrial predictive maintenance prototype built on the synthetic UCI AI4I 2020 dataset. Rather than stopping at a Jupyter notebook, I engineered the full lifecycle: automated dataset ingestion with schema normalization, a configurable data-quality engine with a quarantine layer for corrupt records, physically grounded feature engineering with strict leakage guards, an idempotent relational database layer supporting both MySQL and SQLite via SQLAlchemy, 18 executable ANSI SQL analytical queries, a supervised Random Forest classifier selected via validation PR-AUC (0.9214 PR-AUC, 0.9839 ROC-AUC on the untouched 15% test split), an independent Isolation Forest anomaly detector, 30 passing Pytest tests, and a 5-page industrial Streamlit dashboard wired directly to live database results."

---

## 2. 3-Minute Project Walkthrough

1. **Problem & Data Honesty:** Unexpected equipment failures cause downtime and cost, so predictive maintenance turns sensor observations into actionable risk rankings. I used the official UCI AI4I 2020 dataset (10,000 synthetic rows, 3.39% failure rate, 28.5:1 imbalance) and explicitly documented that it is synthetic, has no real sensor timestamps, and that `Product ID` codes are variant+serial labels rather than persistent machines.
2. **Data Engineering Pipeline (`src/pipeline.py`):**
   - `scripts/download_data.py` pulls UCI ID 601 via `ucimlrepo` with an HTTPS fallback. Inspecting the real payload immediately revealed `UID` instead of `UDI` and binary flags (`TWF..RNF`) instead of a single `Failure Type` column, so `src/ingestion/ingest.py` normalizes headers robustly.
   - `src/processing/validate.py` applies configurable domain rules with `CRITICAL` (quarantined to `data/quarantine/` with JSON audit manifests), `WARNING` (unusual but physically possible rows retained with `quality_status='WARNING'`), and `INFO` (logging the 27 known UCI target/flag quirks without mutating raw ground truth).
   - `src/processing/clean.py` and `features.py` derive zero-leakage physical features (`temp_diff_k`, `angular_velocity_rad_s`, `mechanical_power_w`, `overstrain_proxy_min_nm`, `tool_wear_norm`, `temp_ratio`, `mean_operating_temp_k`).
   - `src/database/repository.py` loads into 6 normalized tables (`pipeline_runs`, `fact_machine_observations`, `data_quality_issues`, `model_registry`, `fact_predictions`, `fact_anomaly_scores`) with `UNIQUE(udi)` for idempotent `incremental` and `full_refresh` modes.
3. **Analytics & Machine Learning:**
   - `sql/analytics.sql` delivers 18 verified SQL queries (CTEs, JOINs, `HAVING`, `CASE`, `ROW_NUMBER`, `RANK`, `DENSE_RANK`).
   - `src/ml/train.py` uses a reproducible stratified 70/15/15 split, enforces forbidden-column checks (`assert_no_leakage_columns`), compares Dummy, balanced Logistic Regression, balanced Random Forest, and standard Random Forest via 5-fold CV on train only, selects the model and F2-optimal threshold (`0.55`) on validation only, and locks the untouched 1,500-row test set in `models/split_manifest.json`.
   - `src/ml/evaluate.py` reports test PR-AUC `0.9214`, ROC-AUC `0.9839`, Recall `0.8431` (43/51), Precision `0.9773` (1 FP), F1 `0.9053`, 95% bootstrap CIs, permutation importance (top 3 are all engineered features!), and slice analysis showing `7/8` missed failures are standalone `TWF`.
   - `src/ml/anomaly.py` runs an independent Isolation Forest (zero target labels) flagging `350` anomalies (`80` failures, `270` non-failures), kept in a separate table `fact_anomaly_scores`.
4. **Product Delivery & QA:**
   - `dashboard/app.py` serves a 5-page dark-navy Streamlit app backed by `DashboardService` (pure Python, unit-tested independently of Streamlit) with working filters and live inference.
   - `pytest -v` passes 30/30 tests on isolated temp SQLite databases with zero external server required.

---

## 3. Core Technical Talking Points

- **Architecture:** Source CSVs → `ingest.py` → `validate.py` (+ `quarantine/` & `quality_report.py`) → `clean.py` → `features.py` → SQLAlchemy Repository (MySQL/SQLite) → ML Engine (`train.py`/`evaluate.py`/`predict.py`/`anomaly.py`) → `DashboardService` & `analytics.sql` → Streamlit UI.
- **Database Design:** `fact_machine_observations` enforces `UNIQUE(udi)`, `CHECK` constraints, and FK `batch_id -> pipeline_runs.run_id`. `fact_predictions` and `fact_anomaly_scores` are intentionally separated with `UNIQUE(observation_id, model_version)` so supervised probabilities and unsupervised anomaly indices are never conflated or double-counted in SQL joins.
- **Feature Engineering:** Converting RPM to `rad/s` (`rpm * 2π/60`) before multiplying by torque gives true mechanical power in Watts (`W`). All derived features are row-wise with fixed physical constants — no batch mean/std — avoiding train-serving skew.
- **Model Selection & Class Imbalance:** On a 3.39% positive rate, `DummyClassifier` achieves **96.6% accuracy** with **0.000 recall**. Selecting by validation **PR-AUC** instead of accuracy favors `random_forest_standard` (`0.9121` val PR-AUC) over `logistic_regression_balanced` (`0.3569`) because the underlying failure boundaries are strongly non-linear interactions.
- **Data Leakage Prevention:** `Failure Type` and `TWF..RNF` directly encode the outcome; `UDI` and `Product ID` are row/serial identifiers; database metadata (`ingested_at`, `batch_id`) doesn't exist before prediction. All are blocked by `assert_no_leakage_columns()`, preprocessing is fitted inside `Pipeline` on train only, and the test split is saved in `split_manifest.json` and evaluated strictly once in `evaluate.py`.
- **Precision vs. Recall:** In predictive maintenance, a **false negative** (missed failure) causes unplanned downtime and repair expense, while a **false positive** causes an inspection cost. Therefore threshold tuning uses **F2-score** (weighting recall 2× over precision) on validation data only.
- **Anomaly Detection vs. Classification:** Isolation Forest learns sensor-space density *without* failure labels (`270/350` anomalies were NOT failures, and `259/339` failures were NOT anomalies), so it catches unusual operating regimes, whereas supervised Random Forest predicts historical failure patterns.

---

## 4. 32 Technical Interview Questions & Answers

### Data Engineering & ETL
1. **How did you handle schema differences between dataset sources?**
   `COLUMN_ALIAS_MAP` in `src/ingestion/ingest.py` normalizes headers (stripping brackets/units and snake-casing) so both `ucimlrepo`'s `UID` / `Machine failure` / `TWF..RNF` format and classic `UDI` / `Air temperature [K]` / `Target` / `Failure Type` CSVs map to one canonical schema.
2. **How is your pipeline idempotent?**
   `fact_machine_observations` has `UNIQUE(udi)`. In `incremental` mode, existing UDIs are skipped so re-running the same 10,000-row CSV inserts `0` rows (verified live: run 2 returned `inserted=0, skipped=10000`). In `full_refresh` mode, existing rows update in place preserving `observation_id` FKs.
3. **Is UDI deduplication the same as CDC?**
   No. Change Data Capture (CDC) reads database transaction logs or reliable event timestamps to track row inserts/updates/deletes. UCI AI4I 2020 has no event timestamps, so FactoryGuard explicitly performs source-identifier (`UDI`) deduplication.
4. **Why separate ingestion, validation, cleaning, and feature engineering?**
   Each stage has one responsibility and clean contract: ingestion preserves raw rows + `_source_row_number`, validation quarantines corrupt rows without hiding errors, cleaning enforces types/labels, and `features.py` stays pure and reusable for both training and live inference.
5. **How does the quarantine layer distinguish corrupt data from rare operating states?**
   `CRITICAL` rules (missing required fields, negative RPM/torque/wear, invalid `product_type`, duplicate UDI, non-finite numbers) quarantine rows to `data/quarantine/quarantine_<run_id>.csv` + JSON manifest. `WARNING` rules (unusual high torque > 85 Nm or process temp slightly below air temp) retain rows with `quality_status='WARNING'`.
6. **What happened when you ingested `simulated_demo_batch.csv`?**
   Out of 26 simulated rows, 21 valid rows were inserted (including 2 warnings retained), 5 corrupt/duplicate rows were quarantined (negative RPM, negative torque, invalid type `X`, missing air temp, duplicate UDI), quality score dropped to `78.85`, run status logged `PARTIAL_SUCCESS`, and all 21 new rows were automatically scored.
7. **How is the data-quality score calculated?**
   `clamp((valid_records / total_records) * 100 - min(15.0, (warning_count / total_records) * 100 * 0.25), 0, 100)`. It returns `0.0` on empty batches or schema failures and also reports component scores (schema, completeness, uniqueness, validity, warning penalty).
8. **How did you handle the 27 UCI AI4I 2020 label quirks?**
   18 rows have `Machine failure=0` with `RNF=1`, and 9 rows have `Machine failure=1` with all five flags `0`. Instead of silently dropping or altering ground truth, validation logs them as `INFO` (`TARGET_FAILURE_MODE_MISMATCH`) and cleaning labels the 9 rows `'Unspecified Failure'`.
9. **How would you scale this ETL pipeline if data grew from 10K rows to 100M rows/day?**
   Replace batch Pandas loads with the included PySpark pattern (`src/spark_extension/spark_etl.py`), partition raw/processed data in object storage (Parquet/Delta/Iceberg) by ingestion date, use native database bulk upsert (`INSERT ... ON DUPLICATE KEY UPDATE` / `COPY`), and orchestrate retries via Airflow or Dagster.
10. **Why didn't you include Kafka or Kubernetes?**
    Adding Kafka for a static 10,000-row CSV creates unnecessary operational complexity with no streaming producer. Engineering maturity means choosing tools matching actual workload scale.

### Database & SQL
11. **Why support both MySQL and SQLite through SQLAlchemy?**
    MySQL (`sql/schema.sql`) is the primary relational DBMS design with InnoDB, `utf8mb4`, `BIGINT`, and foreign keys, while SQLite provides zero-setup local reproducibility and allows the entire Pytest suite to run hermetically without requiring a live MySQL server.
12. **What SQLite compatibility trap did you handle in your ORM models?**
    SQLite only auto-increments `INTEGER PRIMARY KEY`, not `BIGINT`. Using `Integer().with_variant(BigInteger(), "mysql")` keeps native `BIGINT` in MySQL and working auto-increment in SQLite. Also SQLite requires `PRAGMA foreign_keys=ON;` on every connection.
13. **Why use `UNIQUE(observation_id, model_version)` on `fact_predictions`?**
    It makes re-scoring idempotent and prevents duplicate prediction rows from inflating false-positive/false-negative analytics joins.
14. **Why separate `fact_anomaly_scores` from `fact_predictions`?**
    Supervised failure probabilities and unsupervised Isolation Forest unusualness indices measure fundamentally different concepts with different scales and model registries. Separating tables prevents misinterpretation.
15. **How did you keep `sql/analytics.sql` executable on both MySQL and SQLite?**
    By writing pure ANSI SQL (`WITH` CTEs, `INNER JOIN`, `LEFT JOIN`, `CASE`, `HAVING`, `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NULLIF`, explicit `100.0 *` float division) and avoiding dialect-specific functions like `IF()` or `DATEDIFF()`.
16. **Give an example of a window function query you wrote.**
    Query `09_high_risk_observations` uses `ROW_NUMBER() OVER (ORDER BY p.failure_probability DESC, o.udi ASC)` to pull the top 20 highest-risk observations; query `08_failure_mode_distribution` uses `DENSE_RANK()` and `SUM(observations) OVER ()` for mode shares.
17. **What did query `07_tool_wear_distribution` reveal?**
    Failure rate sits around `2.2%–2.7%` below 200 minutes of tool wear, then jumps sharply to **`15.09%`** in `200–249 min` (`121/802`) and `66.67%` in `250+ min` (`2/3`).
18. **How do you guard against SQL injection?**
    ORM operations and filters use SQLAlchemy bound parameters; `src/services/analytics.py` only executes trusted local read-only `SELECT`/`WITH` statements from `sql/analytics.sql` and never builds SQL from untrusted UI inputs.

### Machine Learning & Statistics
19. **Why is accuracy misleading on this dataset?**
    Only `3.39%` of rows are failures. `DummyClassifier(most_frequent)` achieves **`96.60%` accuracy** on the test set while detecting **0 out of 51 failures** (`Recall=0.0`, `PR-AUC=0.0340`).
20. **Why choose PR-AUC over ROC-AUC for model selection?**
    With 96.6% negatives, ROC-AUC's false-positive rate denominator (`1,449` negatives) dampens the visibility of false alarms. PR-AUC (Average Precision) focuses directly on minority-class precision and recall.
21. **Why did Random Forest crush Logistic Regression (`0.9214` vs `0.4420` test PR-AUC)?**
    Failure modes like `PWF` (power below lower bound *or* above upper bound) and `HDF`/`OSF` (joint thresholds on RPM, temp difference, wear×torque, and product type) form non-linear, two-sided decision regions that a linear boundary cannot separate.
22. **Why did unweighted Random Forest beat `balanced_subsample` Random Forest?**
    Balanced weights improved raw recall slightly at the cost of splitting tree probability margins and increasing false alarms; unweighted RF achieved higher CV PR-AUC (`0.8886` vs `0.8695`) and validation PR-AUC (`0.9121` vs `0.8785`), and also produced cleaner precision (`0.9773` vs `0.7143`) on the test set.
23. **How did you prevent train/validation/test leakage?**
    Split first (`70/15/15` stratified, seed `42`, disjoint UDI assertion), wrap imputers/scalers/encoders inside Scikit-learn `Pipeline` fitted on train only, tune model & threshold (`0.55`) on validation only, store exact split UDIs in `models/split_manifest.json`, and run `evaluate.py` once on the untouched test split.
24. **Why did you exclude `Product ID` and `Failure Type`?**
    `Failure Type` directly encodes the outcome (severe target leakage). `Product ID` combines variant letter and serial index, risking memorization of synthetic ordering. Only `Type` (`L`, `M`, `H`) and sensor features are permitted.
25. **Why did your model miss 8 out of 51 test failures?**
    Slice analysis revealed **`7 of the 8` false negatives were standalone `TWF` (Tool Wear Failure)** (recall `0/7`), while `OSF`, `PWF`, and multi-mode failures hit `100%` recall and `HDF` hit `94.12%` (`16/17`). Standalone `TWF` triggers randomly inside a narrow wear window without distinct torque/thermal signatures.
26. **How did you convert rotational speed to mechanical power?**
    `angular_velocity_rad_s = rotational_speed_rpm * (2π / 60)`, then `mechanical_power_w = torque_nm * angular_velocity_rad_s` [Watts]. Multiplying RPM directly by Nm produces incorrect units off by a factor of `2π/60 ≈ 0.1047`.
27. **Does permutation feature importance prove causality?**
    No. It measures how much test PR-AUC drops when one feature column is shuffled (`mechanical_power_w`: `0.1435`, `overstrain_proxy_min_nm`: `0.1214`, `temp_ratio`: `0.0638`). Correlated features (like `rotational_speed_rpm` and `angular_velocity_rad_s`) also share importance mass.
28. **Are your predicted probabilities calibrated?**
    No — formal calibration curves / Brier-score checks and Platt/isotonic calibration were not yet run, so UI risk tiers (`Low`/`Medium`/`High`) are explicitly labeled as prototype scores relative to the `0.55` threshold.
29. **What is the empirical difference between your anomaly detector and classifier?**
    Isolation Forest saw zero failure labels and flagged `350` unusual rows (`3.5%`): only `80` were failures while `270` were normal-outcome outliers, and `259` failures were NOT anomalies. Unsupervised detection surfaces novelty/drift; classification estimates known failure risk.

### Software Engineering & Reliability
30. **How did you make the Streamlit dashboard testable?**
    All SQL aggregation, filtering, report loading, and live inference calls live in pure-Python `src/services/dashboard_service.py`. Pytest verifies empty states, origin filtering, KPI counts, and quarantine loading without needing a browser or running server.
31. **How are secrets and credentials managed?**
    Via environment variables and `.env` (gitignored, template in `.env.example`). `mask_database_url()` redacts passwords before any log message is written.
32. **What are the top 3 improvements you would make for a production deployment?**
    (1) Collect real time-series telemetry (vibration, current, acoustic) with true equipment IDs and timestamps for RUL/lag modeling; (2) add probability calibration, drift monitoring (PSI/KS), and CI/CD (GitHub Actions running `pytest` + `ruff`); (3) deploy behind authenticated API/RBAC with a managed MySQL/PostgreSQL instance and live MySQL integration tests in CI.
