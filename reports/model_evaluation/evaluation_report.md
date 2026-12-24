# FactoryGuard — Held-Out Test Evaluation Report

- **Model Version:** `random_forest_standard_20261223T201711Z`
- **Algorithm:** `RandomForestClassifier(n_estimators=300, max_depth=14, class_weight=None)`
- **Evaluated At (UTC):** 2026-12-23T20:19:09.113055+00:00
- **Test Set Size:** 1500 rows (51 failures, 3.40% positive)
- **Decision Threshold (tuned on validation set only):** `0.55`

> **Prototype Notice:** UCI AI4I 2020 is a synthetic dataset. These metrics reflect prototype holdout evaluation and do not validate real-world factory deployment or safety-critical maintenance use.

## Model Comparison (Held-Out Test Set)

| Model | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dummy_most_frequent | 0.50 | 0.9660 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 |
| logistic_regression_balanced | 0.65 | 0.9153 | 0.8805 | 0.2654 | 0.8431 | 0.4038 | 0.5874 | 0.9373 | 0.4420 |
| random_forest_balanced | 0.29 | 0.9840 | 0.9350 | 0.7143 | 0.8824 | 0.7895 | 0.8427 | 0.9816 | 0.9004 |
| random_forest_standard | 0.55 | 0.9940 | 0.9212 | 0.9773 | 0.8431 | 0.9053 | 0.8669 | 0.9839 | 0.9214 |

## Confusion Matrix (Selected Model on Test Set)

| | Predicted: No Failure | Predicted: Failure |
| --- | ---: | ---: |
| **Actual: No Failure** | TN = 1448 | FP = 1 |
| **Actual: Failure** | FN = 8 | TP = 43 |

### Operational Meaning in Predictive Maintenance
- **False Negatives (8 missed failures):** Highest operational risk — an impending failure is not flagged, potentially causing unexpected downtime or damage.
- **False Positives (1 false alarms):** Triggers unnecessary inspection or maintenance labor cost, though far less severe than catastrophic failure in typical industrial settings.

## 95% Bootstrap Confidence Intervals (Selected Model)

| Metric | 2.5% | 97.5% |
| --- | ---: | ---: |
| pr_auc | 0.8421 | 0.9777 |
| roc_auc | 0.9579 | 0.9981 |
| f1 | 0.8367 | 0.9633 |
| f2 | 0.7797 | 0.9506 |

## Permutation Feature Importance (Non-Causal)

| Rank | Feature | Mean PR-AUC Drop | Std |
| ---: | --- | ---: | ---: |
| 1 | `mechanical_power_w` | 0.14349 | 0.01389 |
| 2 | `overstrain_proxy_min_nm` | 0.12145 | 0.00861 |
| 3 | `temp_ratio` | 0.06384 | 0.01117 |
| 4 | `rotational_speed_rpm` | 0.03965 | 0.00560 |
| 5 | `angular_velocity_rad_s` | 0.02432 | 0.00254 |
| 6 | `temp_diff_k` | 0.01789 | 0.00284 |
| 7 | `product_type` | 0.01745 | 0.00914 |
| 8 | `tool_wear_min` | 0.01461 | 0.00386 |
| 9 | `tool_wear_norm` | 0.01300 | 0.00400 |
| 10 | `torque_nm` | 0.00697 | 0.00556 |
| 11 | `air_temperature_k` | 0.00397 | 0.00253 |
| 12 | `mean_operating_temp_k` | 0.00155 | 0.00293 |
| 13 | `process_temperature_k` | 0.00115 | 0.00255 |

## Recall by Historical Failure Mode (Test Set)

| Mode | Total | Detected | Missed | Recall |
| --- | ---: | ---: | ---: | ---: |
| HDF | 17 | 16 | 1 | 0.9412 |
| HDF+OSF | 1 | 1 | 0 | 1.0000 |
| OSF | 12 | 12 | 0 | 1.0000 |
| OSF+PWF | 1 | 1 | 0 | 1.0000 |
| OSF+TWF | 1 | 1 | 0 | 1.0000 |
| PWF | 12 | 12 | 0 | 1.0000 |
| TWF | 7 | 0 | 7 | 0.0000 |
