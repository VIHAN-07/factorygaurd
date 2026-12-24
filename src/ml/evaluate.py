"""Held-out test-set evaluation, diagnostics, bootstrap CIs, and plots.

Strictly reads the untouched test split recorded in ``models/split_manifest.json``
by ``src/ml/train.py``. Never tunes hyperparameters or decision thresholds on
the test set.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config
from src.database import FactoryGuardRepository, create_db_engine
from src.logging_config import get_logger, setup_logging
from src.ml.schema import TARGET_COLUMN, prepare_model_features
from src.ml.train import (
    BEST_MODEL_FILENAME,
    SPLIT_MANIFEST_FILENAME,
    TRAINING_SUMMARY_FILENAME,
    compute_classification_metrics,
)

LOGGER = get_logger("ml.evaluate")

EVAL_REPORT_JSON = "evaluation_report.json"
EVAL_REPORT_MD = "evaluation_report.md"


def _bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    beta: float = 2.0,
    n_iterations: int = 500,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for PR-AUC, ROC-AUC, F1, Recall, Precision."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    buckets: dict[str, list[float]] = {
        "pr_auc": [],
        "roc_auc": [],
        "f1": [],
        f"f{beta:g}": [],
    }
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = y_prob[idx]
        yhat = (yp >= threshold).astype(int)
        buckets["pr_auc"].append(float(average_precision_score(yt, yp)))
        buckets["roc_auc"].append(float(roc_auc_score(yt, yp)))
        buckets["f1"].append(float(f1_score(yt, yhat, zero_division=0)))
        buckets[f"f{beta:g}"].append(float(fbeta_score(yt, yhat, beta=beta, zero_division=0)))

    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in buckets.items()
        if v
    }


def _slice_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Slice-based error analysis by product_type and recall by failure mode."""
    by_product_type: dict[str, dict[str, Any]] = {}
    for ptype in sorted(test_df["product_type"].unique()):
        mask = (test_df["product_type"] == ptype).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        by_product_type[str(ptype)] = {
            "count": int(mask.sum()),
            "actual_failures": int(yt.sum()),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "recall": round(float(tp / max(tp + fn, 1)), 4) if (tp + fn) > 0 else None,
            "precision": round(float(tp / max(tp + fp, 1)), 4) if (tp + fp) > 0 else None,
        }

    by_failure_mode: dict[str, dict[str, Any]] = {}
    if "failure_type" in test_df.columns:
        fail_mask = y_true == 1
        modes = test_df.loc[fail_mask, "failure_type"].fillna("Unknown")
        preds_fail = y_pred[fail_mask]
        for mode in sorted(modes.unique()):
            mm = (modes == mode).to_numpy()
            detected = int(preds_fail[mm].sum())
            total = int(mm.sum())
            by_failure_mode[str(mode)] = {
                "total_failures": total,
                "detected": detected,
                "missed": total - detected,
                "recall": round(detected / total, 4),
            }

    return {"by_product_type": by_product_type, "by_failure_mode": by_failure_mode}


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Pred: No Failure", "Pred: Failure"])
    ax.set_yticks([0, 1], labels=["Actual: No Failure", "Actual: Failure"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#0F172A"
            ax.text(j, i, f"{int(cm[i, j]):,}", ha="center", va="center", fontsize=14, color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=140)
    for label, (fpr, tpr, auc_val) in curves.items():
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{label} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, label="Random Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    baseline_rate: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=140)
    for label, (prec, rec, ap_val) in curves.items():
        ax.plot(rec, prec, linewidth=2.0, label=f"{label} (AP = {ap_val:.4f})")
    ax.axhline(
        baseline_rate,
        linestyle="--",
        color="#64748B",
        linewidth=1.2,
        label=f"No-Skill Baseline ({baseline_rate:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_feature_importance(importance_rows: list[dict[str, Any]], output_path: Path) -> None:
    top = importance_rows[:12][::-1]
    labels = [r["feature"] for r in top]
    means = [r["importance_mean"] for r in top]
    stds = [r["importance_std"] for r in top]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=140)
    ax.barh(labels, means, xerr=stds, color="#0284C7", edgecolor="#0369A1", capsize=3)
    ax.set_xlabel("Mean Decrease in Average Precision (PR-AUC) on Permutation")
    ax.set_title(
        "Permutation Feature Importance (Non-Causal Predictive Contribution)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _render_markdown_report(report: dict[str, Any]) -> str:
    sel = report["selected_model"]
    cm = sel["confusion_matrix"]
    m = sel["test_metrics_at_tuned_threshold"]
    lines = [
        "# FactoryGuard — Held-Out Test Evaluation Report",
        "",
        f"- **Model Version:** `{sel['model_version']}`",
        f"- **Algorithm:** `{sel['algorithm']}`",
        f"- **Evaluated At (UTC):** {report['evaluated_at_utc']}",
        f"- **Test Set Size:** {report['test_count']} rows "
        f"({report['test_positive_count']} failures, "
        f"{100.0 * report['test_positive_count'] / max(report['test_count'], 1):.2f}% positive)",
        f"- **Decision Threshold (tuned on validation set only):** `{m['threshold']:.2f}`",
        "",
        "> **Prototype Notice:** UCI AI4I 2020 is a synthetic dataset. These metrics "
        "reflect prototype holdout evaluation and do not validate real-world factory "
        "deployment or safety-critical maintenance use.",
        "",
        "## Model Comparison (Held-Out Test Set)",
        "",
        "| Model | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, info in report["candidate_test_comparison"].items():
        tm = info["test_metrics"]
        lines.append(
            f"| {name} | {tm['threshold']:.2f} | {tm['accuracy']:.4f} | "
            f"{tm['balanced_accuracy']:.4f} | {tm['precision']:.4f} | {tm['recall']:.4f} | "
            f"{tm['f1']:.4f} | {tm.get('f2', 0.0):.4f} | {tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Confusion Matrix (Selected Model on Test Set)",
            "",
            "| | Predicted: No Failure | Predicted: Failure |",
            "| --- | ---: | ---: |",
            f"| **Actual: No Failure** | TN = {cm['tn']} | FP = {cm['fp']} |",
            f"| **Actual: Failure** | FN = {cm['fn']} | TP = {cm['tp']} |",
            "",
            "### Operational Meaning in Predictive Maintenance",
            f"- **False Negatives ({cm['fn']} missed failures):** Highest operational risk — "
            "an impending failure is not flagged, potentially causing unexpected downtime or damage.",
            f"- **False Positives ({cm['fp']} false alarms):** Triggers unnecessary inspection "
            "or maintenance labor cost, though far less severe than catastrophic failure in typical "
            "industrial settings.",
            "",
            "## 95% Bootstrap Confidence Intervals (Selected Model)",
            "",
            "| Metric | 2.5% | 97.5% |",
            "| --- | ---: | ---: |",
        ]
    )
    for k, bounds in sel["bootstrap_95_ci"].items():
        lines.append(f"| {k} | {bounds[0]:.4f} | {bounds[1]:.4f} |")

    lines.extend(
        [
            "",
            "## Permutation Feature Importance (Non-Causal)",
            "",
            "| Rank | Feature | Mean PR-AUC Drop | Std |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for idx, row in enumerate(report["feature_importance"], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | {row['importance_mean']:.5f} | {row['importance_std']:.5f} |"
        )

    lines.extend(["", "## Recall by Historical Failure Mode (Test Set)", "", "| Mode | Total | Detected | Missed | Recall |", "| --- | ---: | ---: | ---: | ---: |"])
    for mode, stats in sel["slice_analysis"]["by_failure_mode"].items():
        lines.append(
            f"| {mode} | {stats['total_failures']} | {stats['detected']} | {stats['missed']} | {stats['recall']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_models(
    df: pd.DataFrame,
    config: Optional[AppConfig] = None,
) -> dict[str, Any]:
    """Evaluate all persisted candidate pipelines strictly on the untouched test split."""
    cfg = config or load_config()
    models_dir = cfg.paths.models_dir
    out_dir = cfg.paths.ml_reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = models_dir / SPLIT_MANIFEST_FILENAME
    candidates_path = models_dir / "candidate_pipelines.joblib"
    best_path = models_dir / BEST_MODEL_FILENAME
    training_summary_path = models_dir / TRAINING_SUMMARY_FILENAME

    for required in (manifest_path, candidates_path, best_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required training artifact missing: {required}. Run `python -m src.ml.train` first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_udis = set(manifest["test_udis"])
    test_df = df.loc[df["udi"].isin(test_udis) & df[TARGET_COLUMN].notna()].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Held-out test split matched zero rows in the provided dataset.")

    X_test = prepare_model_features(test_df)
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()
    beta = cfg.ml.threshold_f_beta

    candidate_bundle = joblib.load(candidates_path)
    best_bundle = joblib.load(best_path)
    selected_name = str(candidate_bundle["selected_name"])

    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    candidate_comparison: dict[str, dict[str, Any]] = {}

    for name, pipeline in candidate_bundle["pipelines"].items():
        threshold = float(candidate_bundle["thresholds"][name])
        proba = pipeline.predict_proba(X_test)
        y_prob = proba[:, 1].astype(float) if proba.shape[1] > 1 else np.zeros(len(X_test))
        metrics = compute_classification_metrics(y_test, y_prob, threshold=threshold, beta=beta)
        default_metrics = compute_classification_metrics(y_test, y_prob, threshold=0.50, beta=beta)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, metrics["roc_auc"])
        pr_curves[name] = (prec, rec, metrics["pr_auc"])
        candidate_comparison[name] = {
            "test_metrics": metrics,
            "test_metrics_at_0_50": default_metrics,
        }

    sel_pipe = best_bundle["pipeline"]
    sel_thresh = float(best_bundle["decision_threshold"])
    sel_prob = sel_pipe.predict_proba(X_test)[:, 1].astype(float)
    sel_pred = (sel_prob >= sel_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, sel_pred, labels=[0, 1]).ravel()
    cm_array = np.array([[tn, fp], [fn, tp]])

    bootstrap_ci = _bootstrap_ci(
        y_test,
        sel_prob,
        threshold=sel_thresh,
        beta=beta,
        n_iterations=cfg.ml.bootstrap_iterations,
        seed=cfg.ml.random_seed,
    )
    slices = _slice_analysis(test_df, y_test, sel_pred)

    # Permutation importance on held-out test set using PR-AUC (non-causal)
    perm = permutation_importance(
        sel_pipe,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=15,
        random_state=cfg.ml.random_seed,
        n_jobs=1,
    )
    importance_rows = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(mean_v), 6),
                "importance_std": round(float(std_v), 6),
            }
            for col, mean_v, std_v in zip(
                X_test.columns, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda r: r["importance_mean"],
        reverse=True,
    )

    _plot_confusion_matrix(
        cm_array,
        out_dir / "confusion_matrix.png",
        f"Confusion Matrix — {selected_name} (thresh={sel_thresh:.2f})",
    )
    _plot_roc_curves(roc_curves, out_dir / "roc_curves.png")
    _plot_pr_curves(pr_curves, float(y_test.mean()), out_dir / "precision_recall_curves.png")
    _plot_feature_importance(importance_rows, out_dir / "feature_importance.png")

    training_summary = (
        json.loads(training_summary_path.read_text(encoding="utf-8"))
        if training_summary_path.exists()
        else {}
    )

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_count": int(len(test_df)),
        "test_positive_count": int(y_test.sum()),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "selected_model": {
            "model_version": best_bundle["model_version"],
            "model_name": selected_name,
            "algorithm": best_bundle["algorithm"],
            "decision_threshold": sel_thresh,
            "test_metrics_at_tuned_threshold": candidate_comparison[selected_name]["test_metrics"],
            "test_metrics_at_0_50": candidate_comparison[selected_name]["test_metrics_at_0_50"],
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "classification_report": classification_report(
                y_test,
                sel_pred,
                target_names=["No Failure", "Failure"],
                output_dict=True,
                zero_division=0,
            ),
            "bootstrap_95_ci": bootstrap_ci,
            "slice_analysis": slices,
        },
        "candidate_test_comparison": candidate_comparison,
        "feature_importance": importance_rows,
        "roc_curve_points": {
            k: {
                "fpr": [round(float(x), 4) for x in fpr[:: max(1, len(fpr) // 100)]],
                "tpr": [round(float(x), 4) for x in tpr[:: max(1, len(tpr) // 100)]],
                "auc": round(float(auc_val), 4),
            }
            for k, (fpr, tpr, auc_val) in roc_curves.items()
        },
        "pr_curve_points": {
            k: {
                "precision": [round(float(x), 4) for x in prec[:: max(1, len(prec) // 100)]],
                "recall": [round(float(x), 4) for x in rec[:: max(1, len(rec) // 100)]],
                "ap": round(float(ap_val), 4),
            }
            for k, (prec, rec, ap_val) in pr_curves.items()
        },
        "training_summary_ref": training_summary.get("selection_metric"),
    }

    (out_dir / EVAL_REPORT_JSON).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / EVAL_REPORT_MD).write_text(_render_markdown_report(report), encoding="utf-8")
    LOGGER.info(
        "Evaluation complete: model=%s | Test PR-AUC=%.4f | ROC-AUC=%.4f | Recall=%.4f | Precision=%.4f | F1=%.4f",
        best_bundle["model_version"],
        candidate_comparison[selected_name]["test_metrics"]["pr_auc"],
        candidate_comparison[selected_name]["test_metrics"]["roc_auc"],
        candidate_comparison[selected_name]["test_metrics"]["recall"],
        candidate_comparison[selected_name]["test_metrics"]["precision"],
        candidate_comparison[selected_name]["test_metrics"]["f1"],
    )
    return report


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)

    engine = create_db_engine(cfg.database)
    repo = FactoryGuardRepository(engine)
    df = repo.fetch_observations_df(include_simulated=False)
    if df.empty:
        LOGGER.error("No official observations found in DB. Run `python -m src.pipeline` first.")
        return 1

    report = evaluate_models(df, config=cfg)
    # Persist final test evaluation inside model_registry metrics_json for the active classifier
    sel = report["selected_model"]
    training_summary_path = cfg.paths.models_dir / TRAINING_SUMMARY_FILENAME
    combined_metrics = (
        json.loads(training_summary_path.read_text(encoding="utf-8"))
        if training_summary_path.exists()
        else {}
    )
    combined_metrics["held_out_test_evaluation"] = {
        "metrics": sel["test_metrics_at_tuned_threshold"],
        "confusion_matrix": sel["confusion_matrix"],
        "bootstrap_95_ci": sel["bootstrap_95_ci"],
    }
    best_path = cfg.paths.models_dir / BEST_MODEL_FILENAME
    best_bundle = joblib.load(best_path)
    artifact_rel = (
        str(best_path.relative_to(cfg.paths.root))
        if best_path.is_relative_to(cfg.paths.root)
        else str(best_path)
    )
    repo.register_model(
        model_version=best_bundle["model_version"],
        model_name=best_bundle["model_name"],
        algorithm=best_bundle["algorithm"],
        model_type="classification",
        metrics=combined_metrics,
        artifact_location=artifact_rel,
        feature_version=best_bundle["feature_version"],
        decision_threshold=best_bundle["decision_threshold"],
        is_active=True,
        notes="Evaluated on untouched 15% stratified test split.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
