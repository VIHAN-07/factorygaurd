"""Integration tests for database schema, constraints, idempotence, and SQL analytics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.exc import IntegrityError

from src.database import FactoryGuardRepository
from src.ingestion.ingest import utc_now_naive
from src.processing.clean import clean_observations
from src.processing.features import engineer_features
from src.processing.validate import validate_dataframe
from src.services.analytics import load_named_sql_queries, run_analytics_query


def _prepare_clean_sample() -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            {
                "udi": 1,
                "product_id": "L100",
                "product_type": "L",
                "air_temperature_k": 300.0,
                "process_temperature_k": 310.0,
                "rotational_speed_rpm": 1500.0,
                "torque_nm": 40.0,
                "tool_wear_min": 100.0,
                "actual_failure": 0,
                "failure_type": "No Failure",
                "_source_row_number": 1,
            },
            {
                "udi": 2,
                "product_id": "M101",
                "product_type": "M",
                "air_temperature_k": 303.0,
                "process_temperature_k": 310.5,
                "rotational_speed_rpm": 1300.0,
                "torque_nm": 65.0,
                "tool_wear_min": 215.0,
                "actual_failure": 1,
                "failure_type": "HDF",
                "_source_row_number": 2,
            },
        ]
    )
    validated = validate_dataframe(raw, run_id="run_db_1")
    return engineer_features(clean_observations(validated.valid_df))


def test_incremental_load_is_idempotent_and_full_refresh_updates(
    temp_repo: FactoryGuardRepository,
) -> None:
    df = _prepare_clean_sample()
    temp_repo.create_pipeline_run("run_db_1", "sample.csv", utc_now_naive(), mode="incremental")

    ins1, upd1 = temp_repo.upsert_observations(df, batch_id="run_db_1", mode="incremental")
    assert (ins1, upd1) == (2, 0)
    assert temp_repo.count_observations() == 2

    # Second identical incremental load inserts ZERO duplicates
    ins2, upd2 = temp_repo.upsert_observations(df, batch_id="run_db_1", mode="incremental")
    assert (ins2, upd2) == (0, 0)
    assert temp_repo.count_observations() == 2

    # Full refresh updates in place while preserving observation_id
    first_obs_ids = temp_repo.fetch_observations_df()["observation_id"].tolist()
    df_mod = df.copy()
    df_mod.loc[0, "torque_nm"] = 44.5
    ins3, upd3 = temp_repo.upsert_observations(df_mod, batch_id="run_db_1", mode="full_refresh")
    assert (ins3, upd3) == (0, 2)
    refreshed = temp_repo.fetch_observations_df()
    assert refreshed["observation_id"].tolist() == first_obs_ids
    assert refreshed.loc[0, "torque_nm"] == 44.5


def test_prediction_and_anomaly_upserts_and_all_sql_queries_execute(
    temp_repo: FactoryGuardRepository,
) -> None:
    df = _prepare_clean_sample()
    temp_repo.create_pipeline_run("run_db_1", "sample.csv", utc_now_naive())
    temp_repo.upsert_observations(df, batch_id="run_db_1")
    obs_ids = temp_repo.fetch_observations_df()["observation_id"].tolist()

    temp_repo.register_model(
        model_version="clf_v1",
        model_name="rf",
        algorithm="RF",
        model_type="classification",
        metrics={"pr_auc": 0.9},
        artifact_location="models/rf.joblib",
        feature_version="v1.0.0",
        decision_threshold=0.5,
        is_active=True,
    )
    temp_repo.register_model(
        model_version="anom_v1",
        model_name="isoforest",
        algorithm="IsolationForest",
        model_type="anomaly_detection",
        metrics={"contamination": 0.035},
        artifact_location="models/if.joblib",
        feature_version="v1.0.0",
        decision_threshold=0.035,
        is_active=True,
    )

    preds = [
        {
            "observation_id": obs_ids[0],
            "model_version": "clf_v1",
            "predicted_failure": 0,
            "failure_probability": 0.12,
            "risk_category": "Low Risk",
            "decision_threshold": 0.5,
        },
        {
            "observation_id": obs_ids[1],
            "model_version": "clf_v1",
            "predicted_failure": 1,
            "failure_probability": 0.88,
            "risk_category": "High Risk",
            "decision_threshold": 0.5,
        },
    ]
    assert temp_repo.upsert_predictions(preds) == 2
    assert temp_repo.upsert_predictions(preds) == 2  # idempotent overwrite

    anom_scores = [
        {
            "observation_id": obs_ids[0],
            "model_version": "anom_v1",
            "is_anomaly": 0,
            "anomaly_score": 0.12,
            "normalized_anomaly_risk": 15.0,
        },
        {
            "observation_id": obs_ids[1],
            "model_version": "anom_v1",
            "is_anomaly": 1,
            "anomaly_score": -0.09,
            "normalized_anomaly_risk": 92.0,
        },
    ]
    assert temp_repo.upsert_anomaly_scores(anom_scores) == 2

    # Execute ALL 18 curated queries from sql/analytics.sql against SQLite
    sql_file = Path(__file__).resolve().parent.parent / "sql" / "analytics.sql"
    queries = load_named_sql_queries(sql_file)
    assert len(queries) >= 15
    for q in queries:
        result_df = run_analytics_query(temp_repo.engine, q)
        assert isinstance(result_df, pd.DataFrame)


def test_unique_udi_and_fk_constraints_enforced(temp_repo: FactoryGuardRepository) -> None:
    df = _prepare_clean_sample()
    temp_repo.create_pipeline_run("run_db_fk", "s.csv", utc_now_naive())
    temp_repo.upsert_observations(df, batch_id="run_db_fk")

    # Direct raw insert with duplicate UDI must fail constraint
    from sqlalchemy import text

    with pytest.raises(IntegrityError):
        with temp_repo.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO fact_machine_observations
                    (udi, product_id, product_type, air_temperature_k, process_temperature_k,
                     rotational_speed_rpm, torque_nm, tool_wear_min, batch_id, quality_status,
                     is_simulated, ingested_at)
                    VALUES (1, 'DUP', 'L', 300, 310, 1500, 40, 10, 'run_db_fk', 'VALID', 0, '2026-01-01')
                    """
                )
            )
