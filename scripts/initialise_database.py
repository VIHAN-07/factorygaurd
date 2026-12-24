"""Initialise the FactoryGuard database schema (MySQL or SQLite fallback)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, mask_database_url
from src.database import create_db_engine, init_database_schema, verify_connection
from src.logging_config import get_logger, setup_logging

LOGGER = get_logger("scripts.initialise_database")


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)

    url = cfg.database.build_url()
    LOGGER.info("Initialising FactoryGuard database backend: %s", mask_database_url(url))

    engine = create_db_engine(cfg.database)
    if not verify_connection(engine):
        LOGGER.error(
            "Unable to connect to database (%s). Verify credentials or set "
            "FACTORYGUARD_DB_DIALECT=sqlite in your .env file.",
            mask_database_url(url),
        )
        return 1

    init_database_schema(engine)
    LOGGER.info("Database initialisation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
