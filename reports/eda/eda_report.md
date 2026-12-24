# FactoryGuard — Exploratory Data Analysis Report

- **Generated (UTC):** 2026-12-23T20:15:57.206972+00:00
- **Note:** UCI AI4I 2020 Predictive Maintenance Dataset (synthetic; non-production).
- **Observations:** 10,000 rows x 17 columns
- **Unique Product IDs:** 10,000 *(variant+serial codes, not persistent machines)*
- **Duplicate UDIs:** 0
- **Class Balance:** 339 failures (3.39%) vs 9,661 non-failures (ratio 28.5:1)

## Failure Rate by Product Variant

| Product Type | Observations | Failures | Failure Rate (%) |
| --- | ---: | ---: | ---: |
| H | 1,003 | 21 | 2.094% |
| L | 6,000 | 235 | 3.917% |
| M | 2,997 | 83 | 2.769% |

## Failure-Mode Distribution

| Failure Type | Count |
| --- | ---: |
| No Failure | 9,643 |
| HDF | 106 |
| PWF | 80 |
| OSF | 78 |
| TWF | 42 |
| RNF | 18 |
| OSF+PWF | 11 |
| Unspecified Failure | 9 |
| HDF+OSF | 6 |
| HDF+PWF | 3 |
| OSF+TWF | 2 |
| RNF+TWF | 1 |
| OSF+PWF+TWF | 1 |

## Numeric Sensor & Derived Feature Summary

| Feature | Mean | Std | Min | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `air_temperature_k` | 300.00 | 2.00 | 295.30 | 300.10 | 304.50 |
| `process_temperature_k` | 310.01 | 1.48 | 305.70 | 310.10 | 313.80 |
| `rotational_speed_rpm` | 1538.78 | 179.28 | 1168.00 | 1503.00 | 2886.00 |
| `torque_nm` | 39.99 | 9.97 | 3.80 | 40.10 | 76.60 |
| `tool_wear_min` | 107.95 | 63.65 | 0.00 | 108.00 | 253.00 |
| `temp_diff_k` | 10.00 | 1.00 | 7.60 | 9.80 | 12.10 |
| `mechanical_power_w` | 6279.74 | 1067.42 | 1148.44 | 6271.03 | 10469.92 |
| `overstrain_proxy_min_nm` | 4314.66 | 2826.57 | 0.00 | 4012.95 | 16497.00 |

## Generated Visualisations

- `sensor_distributions.png`
- `correlation_heatmap.png`
- `failure_class_distribution.png`
- `sensor_boxplots_by_failure.png`
- `failure_rate_by_product_type.png`
- `temperature_relationship.png`
- `speed_torque_relationship.png`
