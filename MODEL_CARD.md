# Model Card — FactoryGuard Failure Classifier & Anomaly Detector

> **Prototype & Responsible-Use Disclaimer:** Both models documented below are **educational portfolio prototypes** trained exclusively on the **synthetic** UCI AI4I 2020 Predictive Maintenance Dataset (Repository ID 601). They have **not** been validated on real factory equipment or production telemetry and **must not** be used for safety-critical, regulatory, or autonomous industrial maintenance decisions.

---

## 1. Model Overview

| Attribute | Supervised Classifier | Unsupervised Anomaly Detector |
| --- | --- | --- |
| **Model Version** | `random_forest_standard_20261223T201711Z` | `isoforest_20261223T201939Z` |
| **Algorithm** | `RandomForestClassifier(n_estimators=300, max_depth=14, class_weight=None)` | `IsolationForest(n_estimators=250, contamination=0.035)` |
| **Task** | Binary failure classification (`actual_failure` ∈ {0, 1}) | Unsupervised anomaly detection (no target labels used) |
| **Feature Version** | `v1.0.0` (13 features: 5 raw numeric + 7 derived + 1 categorical) | `v1.0.0` (same 13 non-leaking features) |
| **Decision Threshold** | `0.55` (selected by maximizing F2 on validation split only) | `contamination=0.035` (configuration prior) |
| **Artifact Path** | `models/failure_classifier_latest.joblib` | `models/isolation_forest_latest.joblib` |
| **Trained (UTC)** | `2026-12-23T20:17:11Z` | `2026-12-23T20:19:39Z` |

---

## 2. Dataset Description & Provenance

- **Source:** UCI AI4I 2020 Predictive Maintenance Dataset (ID `601`), Stephan Matzka (2020), licensed under CC BY 4.0.
  URL: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Nature:** **Synthetic** tabular dataset simulating industrial milling-machine operating observations (not real-time factory telemetry and not a fleet of tracked physical machines).
- **Size:** `10,000` observations × `14` raw columns (`UID`, `Product ID`, `Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`).
- **Missing Values:** `0` across all raw columns.
- **Class Distribution:** `9,661` non-failures (`96.61%`) vs `339` failures (`3.39%`) — imbalance ratio **28.5 : 1**.
- **Product Variant Distribution:** `L = 6,000` (3.92% failure rate), `M = 2,997` (2.77%), `H = 1,003` (2.09%).
- **Observed Label Quirks (preserved as-is, logged as `INFO`):**
  - `18` rows have `Machine failure = 0` while `RNF = 1`.
  - `9` rows have `Machine failure = 1` with no individual failure flag set (`Unspecified Failure`).
  - `24` rows trigger multiple failure flags simultaneously (e.g., `OSF+PWF`, `HDF+OSF`).

---

## 3. Intended Use & Out-of-Scope Uses

### Appropriate Uses
- Demonstrating end-to-end ML pipeline engineering, strict leakage prevention, class-imbalance evaluation, threshold tuning, and anomaly detection.
- Educational exploration of how physical sensor interactions (power, thermal gap, wear × torque) relate to synthetic failure modes.

### Inappropriate / Prohibited Uses
- Safety-critical industrial shutdown or maintenance scheduling decisions.
- Treating `product_id` serial codes as persistent physical equipment histories.
- Presenting uncalibrated model scores as guaranteed real-world failure probabilities.
- Labelling every unsupervised Isolation Forest anomaly as a confirmed failure.

---

## 4. Feature Schema & Data Leakage Prevention

### Included Input Features (13 total)
- **Raw Sensors (5):** `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm`, `tool_wear_min`
- **Categorical Variant (1):** `product_type` (`L`, `M`, `H`) — one-hot encoded inside `ColumnTransformer`
- **Engineered Physical Features (7, row-wise, fixed constants only):**
  - `temp_diff_k = process_temperature_k - air_temperature_k` [K]
  - `temp_ratio = process_temperature_k / air_temperature_k` [dimensionless]
  - `mean_operating_temp_k = 0.5 * (air_temperature_k + process_temperature_k)` [K]
  - `angular_velocity_rad_s = rotational_speed_rpm * (2π / 60)` [rad/s]
  - `mechanical_power_w = torque_nm * angular_velocity_rad_s` [W]
  - `tool_wear_norm = tool_wear_min / 240.0` [dimensionless fixed-reference ratio]
  - `overstrain_proxy_min_nm = tool_wear_min * torque_nm` [min·N·m]

### Excluded Columns & Rationale (enforced programmatically by `assert_no_leakage_columns`)
| Excluded Column(s) | Reason |
| --- | --- |
| `actual_failure` / `Machine failure` | Binary classification target variable (outcome). |
| `failure_type` | Direct target leakage — names the failure outcome mode. |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Direct target leakage — binary failure-mode indicators. |
| `UDI` / `UID` | Arbitrary sequential row identifier with no physical meaning. |
| `Product ID` | Serial identifier that risks spurious memorisation/leakage. |
| `observation_id`, `batch_id`, `ingested_at`, `is_simulated`, `quality_status` | Pipeline metadata unavailable at physical prediction time. |

---

## 5. Training & Evaluation Methodology

- **Split Strategy:** Reproducible stratified `70% / 15% / 15%` split (`random_seed = 42`):
  - Training: `7,000` rows (`237` failures)
  - Validation: `1,500` rows (`51` failures)
  - Held-out Test: `1,500` rows (`51` failures) — untouched until `python -m src.ml.evaluate`
- **Leakage-Safe Preprocessing:** `SimpleImputer` + `StandardScaler` (numeric) and `SimpleImputer` + `OneHotEncoder` (categorical) wrapped in Scikit-learn `Pipeline` / `ColumnTransformer` and fitted strictly on the training split.
- **Model Selection & Thresholding:**
  - 5-fold `StratifiedKFold` CV evaluated on the **training set only**.
  - Final model selected on **validation PR-AUC (Average Precision)** (tie-break: validation F2-score).
  - Decision threshold swept (`0.05..0.95`, step `0.01`) strictly on the **validation set** to maximise **F2-score** (prioritising recall to reduce costly missed failures).

---

## 6. Actual Evaluation Results

### Cross-Validation (Training Split, 5-Fold Stratified) & Validation Selection

| Candidate Model | CV PR-AUC (Mean ± Std) | CV ROC-AUC | Val PR-AUC | Selected Val Threshold | Val F2 @ Thresh |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | `0.0339 ± 0.0003` | `0.5000` | `0.0340` | `0.50` | `0.0000` |
| `logistic_regression_balanced` | `0.4786 ± 0.0517` | `0.9281` | `0.3569` | `0.65` | `0.4714` |
| `random_forest_balanced` | `0.8695 ± 0.0465` | `0.9735` | `0.8785` | `0.29` | `0.8555` |
| **`random_forest_standard`** *(Selected)* | **`0.8886 ± 0.0434`** | **`0.9705`** | **`0.9121`** | **`0.55`** | **`0.8765`** |

### Held-Out Test Set Comparison (1,500 rows, 51 failures)

| Model | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | 0.50 | 0.9660 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 |
| `logistic_regression_balanced` | 0.65 | 0.9153 | 0.8805 | 0.2654 | 0.8431 | 0.4038 | 0.5874 | 0.9373 | 0.4420 |
| `random_forest_balanced` | 0.29 | 0.9840 | 0.9350 | 0.7143 | 0.8824 | 0.7895 | 0.8427 | 0.9816 | 0.9004 |
| **`random_forest_standard`** | **0.55** | **0.9940** | **0.9212** | **0.9773** | **0.8431** | **0.9053** | **0.8669** | **0.9839** | **0.9214** |

### Selected Model Confusion Matrix (Held-Out Test Set)

| | Predicted: No Failure | Predicted: Failure |
| --- | ---: | ---: |
| **Actual: No Failure** | `TN = 1,448` | `FP = 1` |
| **Actual: Failure** | `FN = 8` | `TP = 43` |

### 95% Bootstrap Confidence Intervals (500 resamples, Selected Model)
- **PR-AUC:** `[0.8421, 0.9777]`
- **ROC-AUC:** `[0.9579, 0.9981]`
- **F1:** `[0.8367, 0.9633]`
- **F2:** `[0.7797, 0.9506]`

### Slice Error Analysis — Recall by Product Type & Failure Mode (Test Set)

**By Product Type:**
| Type | Test Count | Actual Failures | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L` | 885 | 26 | 23 | 0 | 3 | `1.0000` | `0.8846` |
| `M` | 472 | 20 | 17 | 0 | 3 | `1.0000` | `0.8500` |
| `H` | 143 | 5 | 3 | 1 | 2 | `0.7500` | `0.6000` |

**By Failure Mode (Test Set):**
| Failure Mode | Total | Detected | Missed | Recall |
| --- | ---: | ---: | ---: | ---: |
| `HDF` | 17 | 16 | 1 | `0.9412` |
| `HDF+OSF` | 1 | 1 | 0 | `1.0000` |
| `OSF` | 12 | 12 | 0 | `1.0000` |
| `OSF+PWF` | 1 | 1 | 0 | `1.0000` |
| `OSF+TWF` | 1 | 1 | 0 | `1.0000` |
| `PWF` | 12 | 12 | 0 | `1.0000` |
| **`TWF`** | **7** | **0** | **7** | **`0.0000`** |

### Top Permutation Feature Importances (PR-AUC Drop, Non-Causal)
1. `mechanical_power_w`: `0.1435 ± 0.0139`
2. `overstrain_proxy_min_nm`: `0.1214 ± 0.0086`
3. `temp_ratio`: `0.0638 ± 0.0112`
4. `rotational_speed_rpm`: `0.0396 ± 0.0056`
5. `angular_velocity_rad_s`: `0.0243 ± 0.0025`
6. `temp_diff_k`: `0.0179 ± 0.0028`
7. `product_type`: `0.0174 ± 0.0091`

*Feature importance measures predictive reliance within this specific model and does **not** prove physical causality.*

---

## 7. Unsupervised Anomaly Detection Summary

- **Model:** `IsolationForest(n_estimators=250, contamination=0.035)` fitted on `10,000` official observations using **zero failure labels**.
- **Anomalies Flagged:** `350 / 10,000` (`3.50%`).
- **Post-Hoc Descriptive Overlap (never used in training):**
  - `80` anomalies coincided with historical failures.
  - `270` anomalies were non-failure observations (unusual operating points that did **not** fail).
  - `259` historical failures were **not** flagged as anomalies (e.g., failures occurring inside dense operating clusters).
- This empirically illustrates why **anomaly detection complements rather than replaces supervised failure classification**.

---

## 8. Known Limitations

1. **Synthetic Data:** AI4I 2020 encodes simplified deterministic rules rather than noisy real-world vibration, acoustic, or bearing-degradation telemetry.
2. **Standalone Tool Wear Failures (`TWF`) Missed:** `7` of `8` test false negatives are standalone `TWF` events occurring stochastically inside a narrow tool-wear band without distinctive torque/temperature signatures; a real plant would require wear-rate time series or vibration sensors.
3. **Small Minority Class Support:** Only `51` failures exist in the test split (`H` variant has only `5`), causing wider confidence intervals (`PR-AUC 95% CI: 0.842–0.978`).
4. **Probability Calibration:** Formal calibration (e.g., Platt/isotonic calibration and Brier-score checks) has not been evaluated; risk tiers (`Low`/`Medium`/`High Risk`) are prototype policy cutoffs relative to the `0.55` threshold (`Medium Risk >= 0.275`, `High Risk >= 0.55`).
5. **No Temporal Context:** Observations lack real timestamps and equipment lineage, preventing rolling-window, lag, or survival/RUL modeling.
