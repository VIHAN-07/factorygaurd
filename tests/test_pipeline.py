"""End-to-end ETL pipeline integration tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.create_demo_batch import build_simulated_batch
from src.config import AppConfig
from src.database import FactoryGuardRepository, create_db_engine
from src.pipeline import run_pipeline


def test_pipeline_end_to_end_and_repeat_idempotence(
    temp_config: AppConfig, synthetic_raw_df: pd.DataFrame
) -> None:
    raw_csv = temp_config.paths.raw_dir / "ai4i2020.csv"
    synthetic_raw_df.to_csv(raw_csv, index=False)
    db_url = temp_config.database.build_url()

    summary1 = run_pipeline(
        source_path=raw_csv, mode="incremental", config=temp_config, database_url=db_url, score_models=False
    )
    assert summary1.status == "SUCCESS"
    assert summary1.records_inserted == len(synthetic_raw_df)
    assert summary1.records_rejected == 0
    assert summary1.processed_csv is not None and summary1.processed_csv.exists()

    # Re-ingesting the same CSV inserts ZERO duplicates
    summary2 = run_pipeline(
        source_path=raw_csv, mode="incremental", config=temp_config, database_url=db_url, score_models=False
    )
    assert summary2.status == "SUCCESS"
    assert summary2.records_inserted == 0

    # Simulated dirty demo batch triggers quarantine & PARTIAL_SUCCESS
    demo_csv = temp_config.paths.raw_dir / "simulated_demo_batch.csv"
    build_simulated_batch(start_udi=20001, seed=42).to_csv(demo_csv, index=False)
    summary3 = run_pipeline(
        source_path=demo_csv, mode="incremental", config=temp_config, database_url=db_url, score_models=False
    )
    assert summary3.status == "PARTIAL_SUCCESS"
    assert summary3.records_rejected == 5  # 4 corrupt + 1 duplicate UDI
    assert summary3.quarantine_csv is not None and summary3.quarantine_csv.exists()

    # Schema mismatch logs a FAILED run cleanly without erasing existing records
    bad_csv = temp_config.paths.raw_dir / "broken.csv"
    pd.DataFrame([{"foo": 1, "bar": 2}]).to_csv(bad_csv, index=False)
    summary4 = run_pipeline(
        source_path=bad_csv, mode="incremental", config=temp_config, database_url=db_url, score_models=False
    )
    assert summary4.status == "FAILED"

    repo = FactoryGuardRepository(create_db_engine(database_url=db_url))
    assert repo.count_observations() == len(synthetic_raw_df) + 21
    assert len(repo.fetch_pipeline_runs_df()) == 4
