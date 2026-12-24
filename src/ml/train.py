"""Supervised ML training pipeline with strict leakage prevention and CV.

Workflow:
1. Load labelled official observations from the database (or CSV fallback).
2. Enforce strict exclusion of target-leakage and identifier columns.
3. Perform reproducible stratified 70% train / 15% validation / 15% test split.
4. Save exact split UDI manifest so ``evaluate.py`` tests on untouched holdout data.
5. Run 5-fold stratified CV on the TRAINING split only across candidate models:
   - DummyClassifier (most_frequent naive baseline)
   - LogisticRegression (class_weight='balanced')
   - RandomForestClassifier (class_weight='balanced_subsample')
   - RandomForestClassifier (unweighted baseline comparison)
6. Fit each candidate pipeline on the FULL training split and compare on the
   VALIDATION split using Average Precision (PR-AUC) as primary metric.
7. Tune decision threshold on the VALIDATION split only (maximising F-beta,
   default beta=2.0 to reflect higher cost of missed failures vs false alarms).
8. Persist the selected complete Scikit-learn Pipeline via Joblib and register
   its metadata in ``model_registry`` (and keep test evaluation strictly inside
   ``src/ml/evaluate.py``!).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_VERSION, VALID_PRODUCT_TYPES, AppConfig, load_config
from src.database import FactoryGuardRepository, create_db_engine, init_database_schema
from src.logging_config import get_logger, setup_logging
from src.ml.schema import (
    EXCLUSION_REASONS,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    TARGET_COLUMN,
    assert_no_leakage_columns,
    prepare_model_features,
)

LOGGER = get_logger("ml.train")

BEST_MODEL_FILENAME = "failure_classifier_latest.joblib"
SPLIT_MANIFEST_FILENAME = "split_manifest.json"
TRAINING_SUMMARY_FILENAME = "training_summary.json"


def build_preprocessor() -> ColumnTransformer:
    """Create unfitted ColumnTransformer (fitted strictly on training data)."""
    assert_no_leakage_columns(list(MODEL_NUMERIC_FEATURES) + list(MODEL_CATEGORICAL_FEATURES))
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(MODEL_NUMERIC_FEATURES),
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                categories=[list(VALID_PRODUCT_TYPES)],
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                list(MODEL_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def build_candidate_models(random_seed: int = 42) -> dict[str, tuple[str, Pipeline]]:
    """Construct naive baseline + linear + tree-ensemble candidate pipelines."""
    return {
        "dummy_most_frequent": (
            "DummyClassifier(strategy='most_frequent')",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", DummyClassifier(strategy="most_frequent")),
                ]
            ),
        ),
        "logistic_regression_balanced": (
            "LogisticRegression(class_weight='balanced')",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=random_seed,
                        ),
                    ),
                ]
            ),
        ),
        "random_forest_balanced": (
            "RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced_subsample')",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=12,
                            min_samples_leaf=2,
                            class_weight="balanced_subsample",
                            random_state=random_seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        "random_forest_standard": (
            "RandomForestClassifier(n_estimators=300, max_depth=14, class_weight=None)",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=14,
                            min_samples_leaf=2,
                            class_weight=None,
                            random_state=random_seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    }


def stratified_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform reproducible stratified 70/15/15 split with disjointness assertion."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' missing from training data.")

    labelled = df.loc[df[TARGET_COLUMN].notna()].copy().reset_index(drop=True)
    y = labelled[TARGET_COLUMN].astype(int)
    if y.nunique() < 2:
        raise ValueError("Training dataset must contain both classes (0 and 1).")

    holdout_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        labelled,
        test_size=holdout_ratio,
        stratify=y,
        random_state=random_seed,
    )
    relative_test_ratio = test_ratio / holdout_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df[TARGET_COLUMN].astype(int),
        random_state=random_seed,
    )

    if "udi" in labelled.columns:
        train_udis = set(train_df["udi"])
        val_udis = set(val_df["udi"])
        test_udis = set(test_df["udi"])
        assert train_udis.isdisjoint(val_udis), "Leakage: train and val share UDIs!"
        assert train_udis.isdisjoint(test_udis), "Leakage: train and test share UDIs!"
        assert val_udis.isdisjoint(test_udis), "Leakage: val and test share UDIs!"

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    beta: float = 2.0,
) -> dict[str, float]:
    """Compute imbalance-aware binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) > 1
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        f"f{beta:g}": round(float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both_classes else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4)
        if has_both_classes
        else 0.0,
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Select decision threshold strictly on validation predictions.

    Optimises F-beta (default beta=2.0) to prioritise failure recall while
    penalising excessive false alarms, and records F1-optimal reference too.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_beta_score = -1.0
    best_beta_threshold = 0.50
    best_f1_score = -1.0
    best_f1_threshold = 0.50
    curve_points: list[dict[str, float]] = []

    for thresh in grid:
        preds = (y_val_prob >= thresh).astype(int)
        prec = float(precision_score(y_val, preds, zero_division=0))
        rec = float(recall_score(y_val, preds, zero_division=0))
        f1 = float(f1_score(y_val, preds, zero_division=0))
        fbeta = float(fbeta_score(y_val, preds, beta=beta, zero_division=0))
        curve_points.append(
            {
                "threshold": float(thresh),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                f"f{beta:g}": round(fbeta, 4),
            }
        )
        if fbeta > best_beta_score:
            best_beta_score = fbeta
            best_beta_threshold = float(thresh)
        if f1 > best_f1_score:
            best_f1_score = f1
            best_f1_threshold = float(thresh)

    return {
        "selected_threshold": best_beta_threshold,
        "selected_criterion": f"max_f{beta:g}_on_validation",
        "selected_val_fbeta": round(best_beta_score, 4),
        "f1_optimal_threshold": best_f1_threshold,
        "f1_optimal_val_f1": round(best_f1_score, 4),
        "threshold_curve": curve_points,
    }


def _extract_positive_proba(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    proba = pipeline.predict_proba(X)
    if proba.shape[1] == 1:
        return np.zeros(len(X), dtype=float)
    return proba[:, 1].astype(float)


def train_and_select_model(
    df: pd.DataFrame,
    config: Optional[AppConfig] = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run full CV + validation comparison + threshold tuning without touching test."""
    cfg = config or load_config()
    seed = cfg.ml.random_seed
    beta = cfg.ml.threshold_f_beta

    train_df, val_df, test_df = stratified_train_val_test_split(
        df,
        train_ratio=cfg.ml.train_ratio,
        val_ratio=cfg.ml.val_ratio,
        test_ratio=cfg.ml.test_ratio,
        random_seed=seed,
    )

    X_train = prepare_model_features(train_df)
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    X_val = prepare_model_features(val_df)
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()

    LOGGER.info(
        "Split sizes — train=%d (pos=%d), val=%d (pos=%d), test=%d (pos=%d, held untouched)",
        len(train_df),
        int(y_train.sum()),
        len(val_df),
        int(y_val.sum()),
        len(test_df),
        int(test_df[TARGET_COLUMN].astype(int).sum()),
    )

    cv = StratifiedKFold(n_splits=cfg.ml.cv_folds, shuffle=True, random_state=seed)
    candidates = build_candidate_models(random_seed=seed)

    candidate_results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    val_probs: dict[str, np.ndarray] = {}

    for name, (algo_desc, pipeline) in candidates.items():
        LOGGER.info("Training & cross-validating candidate '%s'...", name)
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "pr_auc": "average_precision",
                "f1": make_scorer(f1_score, zero_division=0),
                "recall": make_scorer(recall_score, zero_division=0),
                "precision": make_scorer(precision_score, zero_division=0),
            },
            n_jobs=1,
        )

        # Fit strictly on full training split
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline

        v_prob = _extract_positive_proba(pipeline, X_val)
        val_probs[name] = v_prob
        val_default = compute_classification_metrics(y_val, v_prob, threshold=0.50, beta=beta)
        # Skip threshold sweep on constant DummyClassifier
        if name.startswith("dummy_"):
            tuning = {
                "selected_threshold": 0.50,
                "selected_criterion": "default_baseline",
                "selected_val_fbeta": val_default[f"f{beta:g}"],
                "f1_optimal_threshold": 0.50,
                "f1_optimal_val_f1": val_default["f1"],
                "threshold_curve": [],
            }
            val_tuned = val_default
        else:
            tuning = tune_threshold_on_validation(y_val, v_prob, beta=beta)
            val_tuned = compute_classification_metrics(
                y_val, v_prob, threshold=tuning["selected_threshold"], beta=beta
            )

        candidate_results[name] = {
            "algorithm": algo_desc,
            "cv_mean_pr_auc": round(float(np.mean(cv_scores["test_pr_auc"])), 4),
            "cv_std_pr_auc": round(float(np.std(cv_scores["test_pr_auc"])), 4),
            "cv_mean_roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_std_roc_auc": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "cv_mean_f1": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_mean_recall": round(float(np.mean(cv_scores["test_recall"])), 4),
            "cv_mean_precision": round(float(np.mean(cv_scores["test_precision"])), 4),
            "val_metrics_at_0_50": val_default,
            "val_metrics_at_tuned_threshold": val_tuned,
            "selected_threshold": tuning["selected_threshold"],
            "f1_optimal_threshold": tuning["f1_optimal_threshold"],
            "threshold_criterion": tuning["selected_criterion"],
            "threshold_curve": tuning["threshold_curve"],
        }
        LOGGER.info(
            "  %-30s CV PR-AUC=%.4f±%.4f | Val PR-AUC=%.4f | Val F%g=%.4f @ thresh=%.2f",
            name,
            candidate_results[name]["cv_mean_pr_auc"],
            candidate_results[name]["cv_std_pr_auc"],
            val_default["pr_auc"],
            beta,
            val_tuned[f"f{beta:g}"],
            tuning["selected_threshold"],
        )

    # Select best NON-dummy model on validation PR-AUC (tie-break: tuned val F-beta)
    non_dummy_names = [k for k in candidate_results if not k.startswith("dummy_")]
    selected_name = max(
        non_dummy_names,
        key=lambda k: (
            candidate_results[k]["val_metrics_at_0_50"]["pr_auc"],
            candidate_results[k]["val_metrics_at_tuned_threshold"][f"f{beta:g}"],
        ),
    )
    selected_info = candidate_results[selected_name]
    selected_pipeline = fitted_pipelines[selected_name]
    selected_threshold = float(selected_info["selected_threshold"])
    trained_at = datetime.now(timezone.utc)
    model_version = f"{selected_name}_{trained_at.strftime('%Y%m%dT%H%M%SZ')}"

    LOGGER.info(
        "Selected model='%s' (version=%s) via validation PR-AUC=%.4f, threshold=%.2f (F%g=%.4f)",
        selected_name,
        model_version,
        selected_info["val_metrics_at_0_50"]["pr_auc"],
        selected_threshold,
        beta,
        selected_info["val_metrics_at_tuned_threshold"][f"f{beta:g}"],
    )

    split_manifest = {
        "random_seed": seed,
        "train_ratio": cfg.ml.train_ratio,
        "val_ratio": cfg.ml.val_ratio,
        "test_ratio": cfg.ml.test_ratio,
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "train_positive_count": int(y_train.sum()),
        "val_positive_count": int(y_val.sum()),
        "test_positive_count": int(test_df[TARGET_COLUMN].astype(int).sum()),
        "train_udis": [int(u) for u in train_df["udi"].tolist()] if "udi" in train_df.columns else [],
        "val_udis": [int(u) for u in val_df["udi"].tolist()] if "udi" in val_df.columns else [],
        "test_udis": [int(u) for u in test_df["udi"].tolist()] if "udi" in test_df.columns else [],
    }

    summary = {
        "model_version": model_version,
        "selected_model_name": selected_name,
        "selected_algorithm": selected_info["algorithm"],
        "selection_metric": "validation_pr_auc (tie-break: validation F2-score)",
        "decision_threshold": selected_threshold,
        "f1_optimal_threshold": selected_info["f1_optimal_threshold"],
        "threshold_f_beta": beta,
        "feature_version": FEATURE_VERSION,
        "feature_columns": list(X_train.columns),
        "excluded_features_and_reasons": EXCLUSION_REASONS,
        "random_seed": seed,
        "trained_at_utc": trained_at.isoformat(),
        "split_sizes": {
            "train": split_manifest["train_count"],
            "val": split_manifest["val_count"],
            "test": split_manifest["test_count"],
        },
        "candidates": {
            k: {mk: mv for mk, mv in v.items() if mk != "threshold_curve"}
            for k, v in candidate_results.items()
        },
        "selected_threshold_curve": selected_info["threshold_curve"],
        "probability_calibration_note": (
            "If the selected model uses class_weight balancing, raw predict_proba "
            "scores represent relative failure risk rankings rather than calibrated "
            "real-world failure probabilities."
        ),
    }

    artifact_path = cfg.paths.models_dir / BEST_MODEL_FILENAME
    versioned_path = cfg.paths.models_dir / f"{model_version}.joblib"
    bundle = {
        "model_version": model_version,
        "model_name": selected_name,
        "algorithm": selected_info["algorithm"],
        "feature_version": FEATURE_VERSION,
        "feature_columns": list(X_train.columns),
        "decision_threshold": selected_threshold,
        "f1_optimal_threshold": selected_info["f1_optimal_threshold"],
        "medium_risk_ratio": cfg.ml.medium_risk_ratio,
        "min_medium_risk_threshold": cfg.ml.min_medium_risk_threshold,
        "trained_at_utc": trained_at.isoformat(),
        "pipeline": selected_pipeline,
    }

    if save_artifacts:
        cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)
        joblib.dump(bundle, versioned_path)
        (cfg.paths.models_dir / SPLIT_MANIFEST_FILENAME).write_text(
            json.dumps(split_manifest, indent=2), encoding="utf-8"
        )
        (cfg.paths.models_dir / TRAINING_SUMMARY_FILENAME).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        # Also save all candidate fitted pipelines for unbiased test comparison in evaluate.py
        all_candidates_path = cfg.paths.models_dir / "candidate_pipelines.joblib"
        joblib.dump(
            {
                "pipelines": fitted_pipelines,
                "thresholds": {k: v["selected_threshold"] for k, v in candidate_results.items()},
                "selected_name": selected_name,
                "model_version": model_version,
            },
            all_candidates_path,
        )
        LOGGER.info("Saved model bundle to %s and versioned copy %s", artifact_path, versioned_path)

    return {
        "bundle": bundle,
        "summary": summary,
        "split_manifest": split_manifest,
        "artifact_path": artifact_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train FactoryGuard supervised machine-failure classifiers."
    )
    parser.add_argument(
        "--include-simulated",
        action="store_true",
        help="Include simulated demo rows in training (default: official dataset only).",
    )
    return parser.parse_args()


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)
    args = parse_args()

    engine = create_db_engine(cfg.database)
    init_database_schema(engine)
    repo = FactoryGuardRepository(engine)

    df = repo.fetch_observations_df(include_simulated=args.include_simulated)
    if df.empty:
        LOGGER.error("No observations found in database. Run `python -m src.pipeline` first.")
        return 1

    result = train_and_select_model(df, config=cfg, save_artifacts=True)
    bundle = result["bundle"]
    summary = result["summary"]
    artifact_rel = (
        str(result["artifact_path"].relative_to(cfg.paths.root))
        if result["artifact_path"].is_relative_to(cfg.paths.root)
        else str(result["artifact_path"])
    )

    repo.register_model(
        model_version=bundle["model_version"],
        model_name=bundle["model_name"],
        algorithm=bundle["algorithm"],
        model_type="classification",
        metrics=summary,
        artifact_location=artifact_rel,
        feature_version=FEATURE_VERSION,
        decision_threshold=bundle["decision_threshold"],
        is_active=True,
        notes=summary["selection_metric"],
    )
    LOGGER.info("Registered active classification model '%s' in model_registry.", bundle["model_version"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
