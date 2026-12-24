"""Tests for pure-Python DashboardService independent of Streamlit."""

from __future__ import annotations

import pandas as pd

from scripts.create_demo_batch import build_simulated_batch
from src.config import AppConfig
from src.database import create_db_engine
from src.pipeline import run_pipeline
from src.services.dashboard_service import DashboardService


def test_dashboard_service_handles_empty_and_populated_db(
    temp_config: AppConfig, synthetic_raw_df: pd.DataFrame
) -> None:
    db_url = temp_config.database.build_url()
    engine = create_db_engine(database_url=db_url)
    from src.database import init_database_schema

    init_database_schema(engine)
    svc = DashboardService(engine=engine, config=temp_config)

    # Empty state safe
    empty_kpis = svc.get_overview_kpis()
    assert empty_kpis["total_observations"] == 0
    assert empty_kpis["latest_pipeline_status"] == "NO RUNS"

    # Populate official + simulated batches
    raw_csv = temp_config.paths.raw_dir / "ai4i2020.csv"
    synthetic_raw_df.to_csv(raw_csv, index=False)
    run_pipeline(source_path=raw_csv, config=temp_config, database_url=db_url, score_models=False)

    demo_csv = temp_config.paths.raw_dir / "simulated_demo_batch.csv"
    build_simulated_batch(start_udi=20001).to_csv(demo_csv, index=False)
    run_pipeline(source_path=demo_csv, config=temp_config, database_url=db_url, score_models=False)

    kpis = svc.get_overview_kpis()
    assert kpis["total_observations"] == len(synthetic_raw_df) + 21
    assert kpis["has_simulated_data"] is True
    assert kpis["simulated_observations"] == 21
    assert kpis["latest_pipeline_status"] == "PARTIAL_SUCCESS"

    official_only = svc.get_enriched_observations_df(data_origin="official")
    sim_only = svc.get_enriched_observations_df(data_origin="simulated")
    assert len(official_only) == len(synthetic_raw_df)
    assert len(sim_only) == 21

    type_l = svc.get_enriched_observations_df(product_type="L")
    assert (type_l["product_type"] == "L").all()

    reports = svc.get_quality_reports()
    assert len(reports) == 2
    quarantined = svc.get_quarantined_records_df()
    assert len(quarantined) == 5
