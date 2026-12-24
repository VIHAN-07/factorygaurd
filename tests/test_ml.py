"""Tests for ML training, evaluation, serialisation, and prediction service."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import AppConfig
from src.ingestion.ingest import ingest_csv
from src.ml.evaluate import evaluate_models
from src.ml.predict import PredictionService
from src.ml.train import stratified_train_val_test_split, train_and_select_model
from src.processing.clean import clean_observations
from src.processing.features import engineer_features
from src.processing.validate import validate_dataframe


def _make_clean_df(temp_config: AppConfig, synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    csv_path = temp_config.paths.raw_dir / "synthetic.csv"
    synthetic_raw_df.to_csv(csv_path, index=False)
    ing = ingest_csv(csv_path)
    val = validate_dataframe(ing.dataframe, run_id=ing.run_id)
    return engineer_features(clean_observations(val.valid_df))


def test_stratified_split_is_reproducible_and_disjoint(
    temp_config: AppConfig, synthetic_raw_df: pd.DataFrame
) -> None:
    df = _make_clean_df(temp_config, synthetic_raw_df)
    tr1, va1, te1 = stratified_train_val_test_split(df, random_seed=42)
    tr2, va2, te2 = stratified_train_val_test_split(df, random_seed=42)

    assert tr1["udi"].tolist() == tr2["udi"].tolist()
    assert va1["udi"].tolist() == va2["udi"].tolist()
    assert te1["udi"].tolist() == te2["udi"].tolist()
    assert set(tr1["udi"]).isdisjoint(va1["udi"])
    assert set(tr1["udi"]).isdisjoint(te1["udi"])
    assert set(va1["udi"]).isdisjoint(te1["udi"])


def test_train_evaluate_serialize_and_predict_end_to_end(
    temp_config: AppConfig, synthetic_raw_df: pd.DataFrame
) -> None:
    df = _make_clean_df(temp_config, synthetic_raw_df)
    train_res = train_and_select_model(df, config=temp_config, save_artifacts=True)
    assert train_res["artifact_path"].exists()
    assert "dummy_most_frequent" in train_res["summary"]["candidates"]
    assert "logistic_regression_balanced" in train_res["summary"]["candidates"]
    assert "random_forest_balanced" in train_res["summary"]["candidates"]

    eval_report = evaluate_models(df, config=temp_config)
    sel_metrics = eval_report["selected_model"]["test_metrics_at_tuned_threshold"]
    assert 0.0 <= sel_metrics["pr_auc"] <= 1.0
    assert (temp_config.paths.ml_reports_dir / "confusion_matrix.png").exists()
    assert (temp_config.paths.ml_reports_dir / "roc_curves.png").exists()
    assert (temp_config.paths.ml_reports_dir / "precision_recall_curves.png").exists()
    assert (temp_config.paths.ml_reports_dir / "feature_importance.png").exists()

    service = PredictionService(artifact_path=train_res["artifact_path"], config=temp_config)
    pred_ok = service.predict_one(
        {
            "product_type": "L",
            "air_temperature_k": 303.5,
            "process_temperature_k": 311.0,
            "rotational_speed_rpm": 1290.0,
            "torque_nm": 68.0,
            "tool_wear_min": 225.0,
        }
    )
    assert pred_ok.risk_category in ("Low Risk", "Medium Risk", "High Risk")
    assert 0.0 <= pred_ok.failure_probability <= 1.0
    assert pred_ok.predicted_failure in (0, 1)

    # Validation guard on invalid prediction payload
    with pytest.raises(ValueError, match="outside valid physical bounds"):
        service.predict_one(
            {
                "product_type": "L",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": -50.0,
                "torque_nm": 40.0,
                "tool_wear_min": 50.0,
            }
        )
    with pytest.raises(ValueError, match="Invalid product_type"):
        service.predict_one(
            {
                "product_type": "Q",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 50.0,
            }
        )
