# FactoryGuard — Industrial Predictive Maintenance & Machine Intelligence Platform

An end-to-end **Data Engineering, Machine Learning, SQL Analytics, and Dashboard** portfolio project built on the official **UCI AI4I 2020 Predictive Maintenance Dataset** (Repository ID `601`).

> **Synthetic Data & Responsible-Use Notice:** The UCI AI4I 2020 dataset is **synthetic**. This project does **not** ingest real-time factory telemetry, track persistent physical machines, or claim production factory deployment. `Product ID` values represent product variant + serial codes (not persistent machine IDs), and `ingested_at` records **pipeline ingestion time** (not physical sensor event time). The trained model is an **educational prototype** and must **not** be used for safety-critical maintenance decisions.

---

## 1. Business Problem & Objectives

Unexpected equipment failures lead to unplanned downtime, repair costs, lost throughput, and equipment damage. FactoryGuard demonstrates the complete industrial data lifecycle across connected, tested software modules:

1. **Automated Data Ingestion** (`ucimlrepo` + HTTPS fallback + manual CSV fallback, robust header normalisation).
2. **Exploratory Data Analysis** (profiling, class imbalance, distributions, correlation, failure-mode breakdowns, 7 PNG charts).
3. **Configurable Data Quality & Quarantine** (`CRITICAL` / `WARNING` / `INFO` severities, retained warnings, quarantined invalid records + JSON manifests, transparent 0–100 quality score).
4. **Cleaning & Physical Feature Engineering** (SI/unit-documented formulas with zero target leakage).
5. **Relational Database Modelling** (MySQL 8.0+ primary DDL in `sql/schema.sql`, SQLAlchemy ORM supporting **both MySQL and SQLite**, idempotent `incremental` and `full_refresh` loading).
6. **Analytical SQL Library** (18 executable ANSI SQL queries covering JOINs, CTEs, `HAVING`, `CASE`, `ROW_NUMBER`, `RANK`, `DENSE_RANK`).
7. **Supervised Failure Prediction** (strict 70/15/15 stratified split, 5-fold CV on train, Dummy / Logistic Regression / Random Forest comparison, validation-only F2 threshold tuning, untouched holdout test evaluation + bootstrap CIs + permutation importance).
8. **Independent Anomaly Detection** (unsupervised Isolation Forest stored separately from supervised probabilities).
9. **Interactive Industrial Dashboard** (5-page dark-navy Streamlit app wired live to the database and saved Joblib model).
10. **Automated Testing & Reproducibility** (30 Pytest tests on isolated temp SQLite databases, structured logging, environment-variable config).

---

## 2. System Architecture

```mermaid
flowchart TD
    A["UCI AI4I 2020 Dataset (ID 601)<br/>+ Simulated Demo Batches"] --> B["Python Ingestion Engine<br/>src/ingestion/ingest.py"]
    B --> C["Data Quality & Validation Engine<br/>src/processing/validate.py"]
    C -- "CRITICAL issues" --> Q["Quarantine Layer<br/>data/quarantine/ (CSV + JSON)"]
    C -- "VALID / WARNING" --> D["Cleaning & Feature Engineering<br/>clean.py + features.py"]
    C --> QR["Quality Reports<br/>reports/data_quality/"]
    D --> E["SQLAlchemy Repository<br/>MySQL (Primary) / SQLite (Fallback)"]
    E --> F["Relational Schema (6 Tables)<br/>pipeline_runs, fact_machine_observations,<br/>data_quality_issues, model_registry,<br/>fact_predictions, fact_anomaly_scores"]
    F --> G["Supervised ML Engine<br/>train.py / evaluate.py / predict.py"]
    F --> H["Unsupervised Anomaly Detection<br/>anomaly.py (Isolation Forest)"]
    G --> F
    H --> F
    F --> I["SQL Analytics (18 Queries)<br/>sql/analytics.sql"]
    F --> J["Dashboard Service<br/>src/services/dashboard_service.py"]
    G --> J
    J --> K["Streamlit Dashboard (5 Pages)<br/>dashboard/app.py"]
```

---

## 3. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Language** | Python 3.11+ (verified on Python `3.13.14` on Windows 11) |
| **Data Engineering** | Pandas, NumPy, SQLAlchemy 2.0, custom ETL pipeline |
| **Database** | MySQL 8.0+ (`PyMySQL` + `cryptography`), SQLite fallback & test DB |
| **Machine Learning** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `IsolationForest`), Joblib |
| **Visualisation & UI** | Plotly, Matplotlib, Streamlit |
| **Testing & Tooling** | Pytest, `python-dotenv`, rotating structured `logging`, Git |
| **Optional Extension** | PySpark equivalent ETL script (`src/spark_extension/spark_etl.py`, separate optional install) |

---

## 4. Dataset Source, Attribution & Limitations

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository ID `601`)
- **Author & License:** Stephan Matzka (2020), [CC BY 4.0](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Actual Downloaded Schema (`ucimlrepo`):** `10,000` rows × `14` columns, `0` nulls:
  - `UID` (normalised to `udi`), `Product ID`, `Type` (`L=6,000`, `M=2,997`, `H=1,003`)
  - `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`
  - `Machine failure` (normalised to `actual_failure`: `0=9,661`, `1=339` — **3.39% failure rate**, **28.5:1 imbalance**)
  - Binary flags `TWF` (`46`), `HDF` (`115`), `PWF` (`95`), `OSF` (`98`), `RNF` (`19`)
- **Header Flexibility:** `src/ingestion/ingest.py` supports both the `ucimlrepo` export (`UID`, `Air temperature`, `Machine failure`, `TWF..RNF`) and bracketed CSV headers (`UDI`, `Air temperature [K]`, `Target`, `Failure Type`).
- **Observed Data Quirks (preserved, logged as `INFO`):** `18` rows have `Machine failure=0` with `RNF=1`, `9` rows have `Machine failure=1` with no active flag (`Unspecified Failure`), and `24` rows have multiple active flags (e.g., `OSF+PWF`).

### Mandatory Data-Leakage Exclusions
`actual_failure` (target), `failure_type`, `TWF/HDF/PWF/OSF/RNF` (direct outcome leakage), `udi` (row identifier), `product_id` (serial code), and database metadata (`batch_id`, `ingested_at`, `quality_status`, `is_simulated`) are blocked programmatically by `src/ml/schema.py:assert_no_leakage_columns()`.

---

## 5. Project Structure

```text
FactoryGuard/
├── data/
│   ├── raw/                  # Downloaded ai4i2020.csv + clearly-labelled simulated_demo_batch.csv
│   ├── processed/            # Cleaned & feature-engineered CSV snapshots per run
│   └── quarantine/           # Rejected CSV records + JSON rejection manifests per run
├── src/
│   ├── config.py             # Centralised paths, DB config, validation rules, ML hyperparameters
│   ├── logging_config.py     # Structured console + rotating file logger
│   ├── pipeline.py           # End-to-end ETL CLI orchestrator
│   ├── ingestion/ingest.py   # CSV loading, header normalisation, schema check, dup detection
│   ├── processing/
│   │   ├── validate.py       # Configurable rule engine (CRITICAL / WARNING / INFO) + quarantine
│   │   ├── quality_report.py # Transparent 0-100 quality score + JSON/MD reports
│   │   ├── clean.py          # Type casting, string normalisation, failure-mode resolution
│   │   ├── features.py       # Unit-correct physical feature engineering
│   │   └── eda.py            # EDA summary JSON/MD + 7 Matplotlib charts
│   ├── database/
│   │   ├── models.py         # SQLAlchemy 2.0 ORM schema (MySQL & SQLite compatible)
│   │   ├── connection.py     # Engine/session factory, SQLite FK pragma, health check
│   │   └── repository.py     # Parameterised idempotent upserts & transactional reads
│   ├── ml/
│   │   ├── schema.py         # Approved features, leakage guards, risk-tier policy
│   │   ├── train.py          # Stratified 70/15/15 split, CV, model selection, F2 threshold tuning
│   │   ├── evaluate.py       # Untouched test evaluation, bootstrap CIs, slice analysis, plots
│   │   ├── predict.py        # PredictionService + batch scoring CLI
│   │   └── anomaly.py        # Unsupervised Isolation Forest + persistence
│   ├── services/
│   │   ├── analytics.py      # Safe read-only executor for sql/analytics.sql
│   │   └── dashboard_service.py # Testable pure-Python data layer for Streamlit
│   └── spark_extension/
│       └── spark_etl.py      # Optional PySpark parity comparison script
├── dashboard/
│   ├── app.py                # Main Streamlit entry point & st.navigation sidebar
│   ├── components/           # Industrial dark-navy CSS theme & reusable UI helpers
│   └── pages/                # overview, machine_health, predictive_analytics, data_quality, pipeline_monitoring
├── scripts/
│   ├── download_data.py      # Automated UCI ID 601 downloader + fallbacks
│   ├── initialise_database.py# Creates schema against configured MySQL or SQLite DB
│   ├── create_demo_batch.py  # Generates simulated incoming batch (valid, stress, corrupt, dup)
│   ├── run_eda.py            # Generates reports/eda/
│   └── run_sql_analytics.py  # Executes & verifies all 18 SQL queries
├── sql/
│   ├── schema.sql            # Production MySQL 8.0+ DDL (InnoDB, utf8mb4, PK/FK/UK/CHECK/INDEX)
│   └── analytics.sql         # 18 portable ANSI SQL analytical queries
├── models/                   # Saved Joblib pipelines, split_manifest.json, metadata JSON
├── reports/                  # Real generated EDA, data-quality, ML evaluation & SQL reports
├── tests/                    # 30 Pytest unit & integration tests (isolated temp SQLite)
├── .env.example              # Environment variable template (no committed secrets)
├── requirements.txt          # Minimal core runtime dependencies
├── MODEL_CARD.md             # Model metadata, real metrics, slice errors & limitations
├── INTERVIEW_GUIDE.md        # 60s/3m pitch, talking points & 32 technical Q&As
└── LICENSE                   # MIT (code) + CC BY 4.0 attribution (dataset)
```

---

## 6. Installation & Setup

### Windows 11 (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### Linux / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

---

## 7. Database Configuration (MySQL & SQLite Fallback)

All credentials come from environment variables / `.env` (never hardcoded; passwords are masked in logs by `mask_database_url()`).

### Option A — SQLite Fallback (Default, Zero Setup)
```env
FACTORYGUARD_DB_DIALECT=sqlite
FACTORYGUARD_SQLITE_PATH=data/factoryguard.db
```

### Option B — MySQL 8.0+ (Primary Relational Design)
1. Apply `sql/schema.sql` using your MySQL client:
   ```powershell
   mysql -u root -p < sql/schema.sql
   ```
2. Update `.env`:
   ```env
   FACTORYGUARD_DB_DIALECT=mysql
   MYSQL_HOST=127.0.0.1
   MYSQL_PORT=3306
   MYSQL_USER=your_mysql_user
   MYSQL_PASSWORD=your_mysql_password
   MYSQL_DATABASE=factoryguard
   ```
3. Verify and initialise via Python:
   ```powershell
   python scripts/initialise_database.py
   ```

> **Environment Note:** During automated local execution on this machine, MySQL Server `26.7` was running and required credentials (`ERROR 1045: Access denied for user 'root'@'localhost'`). All live verification runs and generated reports below were therefore executed cleanly on the **SQLite fallback backend**.

### Relational Schema Summary (6 Tables)
- **`pipeline_runs`** — ETL execution audit log (`run_id`, `source`, `is_simulated`, `mode`, `started_at`, `completed_at`, `status`, row counts, `quality_score`, `duration_ms`, `error_summary`).
- **`fact_machine_observations`** — Validated observations with `UNIQUE(udi)`, `CHECK` constraints, FK `batch_id -> pipeline_runs.run_id`, engineered `temp_diff_k` & `mechanical_power_w`, and `ingested_at` (ingestion time).
- **`data_quality_issues`** — Per-record findings (`CRITICAL`, `WARNING`, `INFO`) linked to `pipeline_runs.run_id`.
- **`model_registry`** — Versioned registry for supervised classifiers and unsupervised anomaly detectors.
- **`fact_predictions`** — Supervised risk scores with `UNIQUE(observation_id, model_version)` and `CHECK` constraints on probability and risk tier.
- **`fact_anomaly_scores`** — Unsupervised Isolation Forest scores kept in a dedicated table so anomaly indices are never conflated with failure probabilities.

---

## 8. End-to-End Execution Commands (Verified)

Using the virtual environment Python (`.venv\Scripts\python.exe` on Windows, or `python` when activated):

```powershell
# 1. Download official UCI AI4I 2020 dataset (manual fallback: place ai4i2020.csv in data/raw/)
python scripts/download_data.py

# 2. Initialise database schema (SQLite default or MySQL via .env)
python scripts/initialise_database.py

# 3. Run ETL pipeline on official dataset (run twice to verify idempotence)
python -m src.pipeline
python -m src.pipeline

# 4. Generate EDA report and 7 visualisations under reports/eda/
python scripts/run_eda.py

# 5. Train & select supervised model (validation split only; test untouched)
python -m src.ml.train

# 6. Evaluate strictly on untouched 15% stratified test split
python -m src.ml.evaluate

# 7. Batch-score all observations in DB with active classifier
python -m src.ml.predict

# 8. Fit independent Isolation Forest anomaly detector & score DB observations
python -m src.ml.anomaly

# 9. (Optional) Generate & ingest a clearly-labelled simulated batch with corrupt rows
python scripts/create_demo_batch.py
python -m src.pipeline --source data/raw/simulated_demo_batch.csv --simulated

# 10. Execute & verify all 18 curated SQL queries in sql/analytics.sql
python scripts/run_sql_analytics.py

# 11. Run automated Pytest suite (isolated temp SQLite, zero external dependencies)
pytest -v

# 12. Launch interactive Streamlit dashboard
streamlit run dashboard/app.py
```

---

## 9. Verified Actual Results

### ETL & Data Quality Results
| Pipeline Run | Source | Status | Received | Valid | Inserted | Rejected (Quarantined) | Quality Score | Duration |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Load #1 | `ai4i2020.csv` | `SUCCESS` | 10,000 | 10,000 | 10,000 | 0 | `100.00` | 4,984 ms |
| Official Load #2 (Idempotence) | `ai4i2020.csv` | `SUCCESS` | 10,000 | 10,000 | **0** | 0 | `100.00` | 3,895 ms |
| Simulated Demo Batch | `simulated_demo_batch.csv` | `PARTIAL_SUCCESS` | 26 | 21 | 21 | **5** | `78.85` | 5,222 ms |

*Official dataset logged `27` `INFO` notes for UCI target/flag quirks (18 `RNF=1` with `Machine failure=0`; 9 `Machine failure=1` with no flag set). Simulated batch quarantined 4 corrupt rows + 1 duplicate UDI and retained 2 high-stress `WARNING` rows.*

### Machine Learning Results — Untouched Held-Out Test Set (`1,500` rows, `51` failures)
| Model | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | 0.50 | 0.9660 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 |
| `logistic_regression_balanced` | 0.65 | 0.9153 | 0.8805 | 0.2654 | 0.8431 | 0.4038 | 0.5874 | 0.9373 | 0.4420 |
| `random_forest_balanced` | 0.29 | 0.9840 | 0.9350 | 0.7143 | 0.8824 | 0.7895 | 0.8427 | 0.9816 | 0.9004 |
| **`random_forest_standard`** *(Selected)* | **0.55** | **0.9940** | **0.9212** | **0.9773** | **0.8431** | **0.9053** | **0.8669** | **0.9839** | **0.9214** |

- **Test Confusion Matrix:** `TN = 1,448`, `FP = 1`, `FN = 8`, `TP = 43`.
- **95% Bootstrap CIs:** PR-AUC `[0.8421, 0.9777]`, ROC-AUC `[0.9579, 0.9981]`, F1 `[0.8367, 0.9633]`.
- **Key Error Finding:** `7` of `8` missed test failures are standalone `TWF` (Tool Wear Failure) events (`0/7` recall), while `OSF` (`12/12`), `PWF` (`12/12`), and multi-mode failures hit `100%` recall and `HDF` hit `94.1%` (`16/17`).
- **Top 3 Permutation Features (Non-Causal):** `mechanical_power_w` (`0.1435`), `overstrain_proxy_min_nm` (`0.1214`), `temp_ratio` (`0.0638`).
- **Isolation Forest Anomaly Detection:** `350 / 10,000` official rows flagged (`3.50%`): `80` coincided with historical failures, `270` were non-failure outliers, and `259` historical failures were not anomalies.

See full details in [`MODEL_CARD.md`](MODEL_CARD.md), [`reports/model_evaluation/evaluation_report.md`](reports/model_evaluation/evaluation_report.md), [`reports/eda/eda_report.md`](reports/eda/eda_report.md), and [`reports/sql_analytics/sql_analytics_report.md`](reports/sql_analytics/sql_analytics_report.md).

### Generated Analytical Plots
- EDA: `reports/eda/sensor_distributions.png`, `correlation_heatmap.png`, `failure_class_distribution.png`, `sensor_boxplots_by_failure.png`, `failure_rate_by_product_type.png`, `temperature_relationship.png`, `speed_torque_relationship.png`
- Evaluation: `reports/model_evaluation/confusion_matrix.png`, `roc_curves.png`, `precision_recall_curves.png`, `feature_importance.png`

---

## 10. Optional PySpark Extension

`src/spark_extension/spark_etl.py` mirrors the schema definition, validity filtering, UDI deduplication, physics-based feature engineering, and product-type aggregation in PySpark, with numerical parity verification against Pandas. Install Java 11/17 and `pyspark` separately to run it:

```powershell
pip install pyspark
python -m src.spark_extension.spark_etl
```

**Honesty note:** At `10,000` rows (~0.5 MB), Pandas outperforms PySpark because JVM startup and Spark scheduling overhead dominate execution time. The extension exists purely to illustrate horizontal migration patterns for multi-gigabyte industrial workloads.

---

## 11. Security, Limitations & Future Improvements

- **Security:** Environment-based secrets, password masking in logs, SQLAlchemy bound parameters, read-only SQL check in `analytics.py`, strict input range validation in `PredictionService`, and `.gitignore` exclusions for `.env` and local DBs. Do **not** load untrusted Joblib files from external sources.
- **Limitations:** Synthetic dataset (no true timestamps or persistent equipment IDs), uncalibrated prototype risk scores, standalone `TWF` blind spot without wear-rate time series, small minority-class test support (`51` failures), and live MySQL execution unverified in this environment due to local root password requirement.
- **Future Improvements:** Real sensor time-series ingestion with equipment lineage, probability calibration (Platt/isotonic + Brier score), automated data/model drift monitoring (PSI/KS), GitHub Actions CI running `pytest` + live MySQL service container, and REST API serving (FastAPI) with authentication.
