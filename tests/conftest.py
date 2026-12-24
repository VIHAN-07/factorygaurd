"""Shared Pytest fixtures using isolated temporary directories and SQLite databases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import AppConfig, DatabaseConfig, MLConfig, PathsConfig, ValidationRules
from src.database import FactoryGuardRepository, create_db_engine, init_database_schema


def make_synthetic_ai4i_df(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic AI4I-shaped dataset for unit/integration tests."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for i in range(1, n_rows + 1):
        is_fail = 1 if i <= max(18, int(n_rows * 0.12)) else 0
        ptype = str(rng.choice(["L", "M", "H"], p=[0.6, 0.3, 0.1]))
        if is_fail:
            air_t = round(float(rng.normal(303.2, 0.8)), 1)
            proc_t = round(float(air_t + rng.normal(7.9, 0.5)), 1)
            rpm = int(round(rng.normal(1310, 50)))
            torque = round(float(rng.normal(66.0, 5.0)), 1)
            wear = int(round(rng.uniform(195, 240)))
            hdf = 1 if (i % 3 == 0) else 0
            osf = 1 if (i % 3 == 1) else 0
            pwf = 1 if (i % 3 == 2) else 0
            twf = 0
            rnf = 0
        else:
            air_t = round(float(rng.normal(299.6, 1.4)), 1)
            proc_t = round(float(air_t + rng.normal(10.3, 0.7)), 1)
            rpm = int(round(rng.normal(1560, 120)))
            torque = round(max(10.0, float(rng.normal(38.5, 7.0))), 1)
            wear = int(round(rng.uniform(0, 190)))
            hdf = osf = pwf = twf = rnf = 0

        rows.append(
            {
                "UDI": i,
                "Product ID": f"{ptype}{47180 + i}",
                "Type": ptype,
                "Air temperature [K]": air_t,
                "Process temperature [K]": proc_t,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
                "Target": is_fail,
                "TWF": twf,
                "HDF": hdf,
                "PWF": pwf,
                "OSF": osf,
                "RNF": rnf,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture()
def temp_config(tmp_path: Path) -> AppConfig:
    paths = PathsConfig(
        root=tmp_path,
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        processed_dir=tmp_path / "data" / "processed",
        quarantine_dir=tmp_path / "data" / "quarantine",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        eda_reports_dir=tmp_path / "reports" / "eda",
        quality_reports_dir=tmp_path / "reports" / "data_quality",
        ml_reports_dir=tmp_path / "reports" / "model_evaluation",
        sql_reports_dir=tmp_path / "reports" / "sql_analytics",
        sql_dir=Path(__file__).resolve().parent.parent / "sql",
        logs_dir=tmp_path / "logs",
    )
    paths.ensure_directories()
    db_cfg = DatabaseConfig(
        dialect="sqlite",
        explicit_url="",
        sqlite_path=str(tmp_path / "data" / "test_factoryguard.db"),
    )
    ml_cfg = MLConfig(random_seed=42, cv_folds=3, bootstrap_iterations=40)
    return AppConfig(paths=paths, database=db_cfg, validation=ValidationRules(), ml=ml_cfg)


@pytest.fixture()
def temp_repo(temp_config: AppConfig) -> FactoryGuardRepository:
    engine = create_db_engine(temp_config.database)
    init_database_schema(engine)
    return FactoryGuardRepository(engine)


@pytest.fixture()
def synthetic_raw_df() -> pd.DataFrame:
    return make_synthetic_ai4i_df(n_rows=300, seed=42)
