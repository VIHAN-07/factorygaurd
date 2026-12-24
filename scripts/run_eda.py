"""Generate Exploratory Data Analysis report and PNG charts from the DB or CSV."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.database import FactoryGuardRepository, create_db_engine
from src.ingestion.ingest import ingest_csv
from src.logging_config import get_logger, setup_logging
from src.processing.clean import clean_observations
from src.processing.eda import generate_eda_report
from src.processing.validate import validate_dataframe

LOGGER = get_logger("scripts.run_eda")


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)

    df = None
    try:
        engine = create_db_engine(cfg.database)
        repo = FactoryGuardRepository(engine)
        if repo.count_observations() > 0:
            df = repo.fetch_observations_df(include_simulated=False)
            LOGGER.info("Loaded %d official observations from database for EDA.", len(df))
    except Exception as exc:
        LOGGER.warning("Could not load from DB (%s); falling back to raw CSV.", exc)

    if df is None or df.empty:
        ingestion = ingest_csv(cfg.paths.raw_dataset_path, is_simulated=False)
        validation = validate_dataframe(ingestion.dataframe, run_id=ingestion.run_id)
        df = clean_observations(validation.valid_df)
        LOGGER.info("Loaded %d cleaned rows from raw CSV for EDA.", len(df))

    generate_eda_report(df, output_dir=cfg.paths.eda_reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
