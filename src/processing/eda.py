"""Exploratory Data Analysis (EDA) module generating summaries and charts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.logging_config import get_logger
from src.processing.features import engineer_features

LOGGER = get_logger("processing.eda")

SENSOR_COLUMNS = [
    ("air_temperature_k", "Air Temperature [K]"),
    ("process_temperature_k", "Process Temperature [K]"),
    ("rotational_speed_rpm", "Rotational Speed [rpm]"),
    ("torque_nm", "Torque [Nm]"),
    ("tool_wear_min", "Tool Wear [min]"),
]


def _save_sensor_histograms(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), dpi=130)
    axes_flat = axes.ravel()
    cols = SENSOR_COLUMNS + [("temp_diff_k", "Temp Difference [K]")]
    for ax, (col, label) in zip(axes_flat, cols):
        ax.hist(df[col].dropna(), bins=35, color="#0284C7", edgecolor="#0F172A", alpha=0.85)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Sensor Measurement Distributions (AI4I 2020 Synthetic Dataset)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    corr_cols = [
        "air_temperature_k",
        "process_temperature_k",
        "temp_diff_k",
        "rotational_speed_rpm",
        "torque_nm",
        "mechanical_power_w",
        "tool_wear_min",
        "actual_failure",
    ]
    present = [c for c in corr_cols if c in df.columns]
    corr = df[present].astype(float).corr()

    fig, ax = plt.subplots(figsize=(8.6, 7.0), dpi=130)
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = [c.replace("_", " ") for c in present]
    ax.set_xticks(range(len(present)), labels=labels, rotation=38, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(present)), labels=labels, fontsize=8.5)
    for i in range(len(present)):
        for j in range(len(present)):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.55 else "#0F172A"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Pearson Correlation Heatmap (Numeric Features & Target)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_failure_distribution(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=130)

    counts = df["actual_failure"].value_counts().sort_index()
    labels = ["No Failure (0)", "Failure (1)"]
    vals = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    bars = axes[0].bar(labels, vals, color=["#0F766E", "#DC2626"], width=0.55)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / max(sum(vals), 1)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            v + max(vals) * 0.015,
            f"{v:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_title("Binary Target Distribution (Severe Class Imbalance)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Observations")
    axes[0].grid(axis="y", alpha=0.25)

    # Failure modes excluding 'No Failure'
    mode_series = df.loc[df["failure_type"] != "No Failure", "failure_type"].value_counts()
    axes[1].barh(mode_series.index[::-1], mode_series.values[::-1], color="#D97706")
    axes[1].set_title("Failure-Mode Breakdown (Excl. 'No Failure')", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Observation Count")
    axes[1].grid(axis="x", alpha=0.25)
    for idx, val in enumerate(mode_series.values[::-1]):
        axes[1].text(val + 1, idx, str(int(val)), va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_sensor_boxplots_by_failure(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=130)
    cols = SENSOR_COLUMNS + [("mechanical_power_w", "Mechanical Power [W]")]
    for ax, (col, label) in zip(axes.ravel(), cols):
        g0 = df.loc[df["actual_failure"] == 0, col].dropna()
        g1 = df.loc[df["actual_failure"] == 1, col].dropna()
        bp = ax.boxplot([g0, g1], tick_labels=["No Failure", "Failure"], patch_artist=True)
        bp["boxes"][0].set_facecolor("#99F6E4")
        bp["boxes"][1].set_facecolor("#FCA5A5")
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Sensor Measurements Grouped by Historical Failure Outcome", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_failure_rate_by_product_type(df: pd.DataFrame, out_path: Path) -> None:
    grouped = (
        df.groupby("product_type", as_index=False)
        .agg(observations=("actual_failure", "count"), failures=("actual_failure", "sum"))
    )
    grouped["failure_rate_pct"] = 100.0 * grouped["failures"] / grouped["observations"].clip(lower=1)
    grouped = grouped.sort_values("failure_rate_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=130)
    bars = ax.bar(grouped["product_type"], grouped["failure_rate_pct"], color=["#DC2626", "#D97706", "#0284C7"], width=0.5)
    for bar, row in zip(bars, grouped.itertuples(index=False)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row.failure_rate_pct + 0.08,
            f"{row.failure_rate_pct:.2f}%\n({int(row.failures)}/{int(row.observations)})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xlabel("Product Quality Variant (L=Low, M=Medium, H=High)")
    ax.set_ylabel("Historical Failure Rate (%)")
    ax.set_title("Historical Failure Rate by Product Variant", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_relationship_scatterplots(df: pd.DataFrame, out_path_temp: Path, out_path_mech: Path) -> None:
    normal = df.loc[df["actual_failure"] == 0]
    failed = df.loc[df["actual_failure"] == 1]

    # Temperature relationship
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=130)
    ax.scatter(normal["air_temperature_k"], normal["process_temperature_k"], s=10, alpha=0.28, color="#38BDF8", label="No Failure")
    ax.scatter(failed["air_temperature_k"], failed["process_temperature_k"], s=24, alpha=0.85, color="#DC2626", label="Failure")
    ax.set_xlabel("Air Temperature [K]")
    ax.set_ylabel("Process Temperature [K]")
    ax.set_title("Process vs Air Temperature by Failure Outcome", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path_temp)
    plt.close(fig)

    # Speed vs torque relationship
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=130)
    ax.scatter(normal["rotational_speed_rpm"], normal["torque_nm"], s=10, alpha=0.28, color="#14B8A6", label="No Failure")
    ax.scatter(failed["rotational_speed_rpm"], failed["torque_nm"], s=24, alpha=0.85, color="#DC2626", label="Failure")
    ax.set_xlabel("Rotational Speed [rpm]")
    ax.set_ylabel("Torque [Nm]")
    ax.set_title("Torque vs Rotational Speed by Failure Outcome", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path_mech)
    plt.close(fig)


def generate_eda_report(df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """Run comprehensive EDA and write JSON, Markdown, and PNG charts to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched = engineer_features(df)
    labelled = enriched.loc[enriched["actual_failure"].notna()].copy()
    labelled["actual_failure"] = labelled["actual_failure"].astype(int)

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    failure_count = int(labelled["actual_failure"].sum())
    non_failure_count = int(len(labelled) - failure_count)
    failure_rate = float(failure_count / max(len(labelled), 1))

    numeric_summary: dict[str, dict[str, float]] = {}
    for col in [c[0] for c in SENSOR_COLUMNS] + ["temp_diff_k", "mechanical_power_w", "overstrain_proxy_min_nm"]:
        s = enriched[col].dropna()
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "p25": round(float(np.percentile(s, 25)), 3),
            "median": round(float(s.median()), 3),
            "p75": round(float(np.percentile(s, 75)), 3),
            "max": round(float(s.max()), 3),
        }

    failure_modes = {
        str(k): int(v)
        for k, v in labelled["failure_type"].fillna("Unknown").value_counts().items()
    }
    product_type_stats = {}
    for ptype, grp in labelled.groupby("product_type"):
        cnt = int(len(grp))
        fails = int(grp["actual_failure"].sum())
        product_type_stats[str(ptype)] = {
            "count": cnt,
            "failures": fails,
            "failure_rate_pct": round(100.0 * fails / max(cnt, 1), 3),
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_note": "UCI AI4I 2020 Predictive Maintenance Dataset (synthetic; non-production).",
        "row_count": n_rows,
        "column_count": n_cols,
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_udis": int(df["udi"].duplicated().sum()) if "udi" in df.columns else 0,
        "unique_product_ids": int(df["product_id"].nunique()) if "product_id" in df.columns else 0,
        "class_distribution": {
            "labelled_rows": int(len(labelled)),
            "no_failure": non_failure_count,
            "failure": failure_count,
            "failure_rate_pct": round(100.0 * failure_rate, 3),
            "imbalance_ratio": round(non_failure_count / max(failure_count, 1), 2),
        },
        "failure_modes": failure_modes,
        "failure_rate_by_product_type": product_type_stats,
        "sensor_summary": numeric_summary,
    }

    # Generate meaningful analytical visualisations
    _save_sensor_histograms(enriched, output_dir / "sensor_distributions.png")
    _save_correlation_heatmap(labelled, output_dir / "correlation_heatmap.png")
    _save_failure_distribution(labelled, output_dir / "failure_class_distribution.png")
    _save_sensor_boxplots_by_failure(labelled, output_dir / "sensor_boxplots_by_failure.png")
    _save_failure_rate_by_product_type(labelled, output_dir / "failure_rate_by_product_type.png")
    _save_relationship_scatterplots(
        labelled,
        output_dir / "temperature_relationship.png",
        output_dir / "speed_torque_relationship.png",
    )

    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# FactoryGuard — Exploratory Data Analysis Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Note:** {summary['dataset_note']}",
        f"- **Observations:** {n_rows:,} rows x {n_cols} columns",
        f"- **Unique Product IDs:** {summary['unique_product_ids']:,} *(variant+serial codes, not persistent machines)*",
        f"- **Duplicate UDIs:** {summary['duplicate_udis']}",
        f"- **Class Balance:** {failure_count:,} failures ({summary['class_distribution']['failure_rate_pct']:.2f}%) "
        f"vs {non_failure_count:,} non-failures (ratio {summary['class_distribution']['imbalance_ratio']}:1)",
        "",
        "## Failure Rate by Product Variant",
        "",
        "| Product Type | Observations | Failures | Failure Rate (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for ptype, st in product_type_stats.items():
        md_lines.append(f"| {ptype} | {st['count']:,} | {st['failures']:,} | {st['failure_rate_pct']:.3f}% |")

    md_lines.extend(["", "## Failure-Mode Distribution", "", "| Failure Type | Count |", "| --- | ---: |"])
    for mode, cnt in failure_modes.items():
        md_lines.append(f"| {mode} | {cnt:,} |")

    md_lines.extend(["", "## Numeric Sensor & Derived Feature Summary", "", "| Feature | Mean | Std | Min | Median | Max |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for feat, st in numeric_summary.items():
        md_lines.append(
            f"| `{feat}` | {st['mean']:.2f} | {st['std']:.2f} | {st['min']:.2f} | {st['median']:.2f} | {st['max']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## Generated Visualisations",
            "",
            "- `sensor_distributions.png`",
            "- `correlation_heatmap.png`",
            "- `failure_class_distribution.png`",
            "- `sensor_boxplots_by_failure.png`",
            "- `failure_rate_by_product_type.png`",
            "- `temperature_relationship.png`",
            "- `speed_torque_relationship.png`",
            "",
        ]
    )
    (output_dir / "eda_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    LOGGER.info("Generated EDA summary and 7 plots in %s", output_dir)
    return summary
