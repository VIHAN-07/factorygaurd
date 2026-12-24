"""Structured logging configuration for FactoryGuard."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

_CONFIGURED_HANDLERS_KEY = "_factoryguard_configured"


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[Path] = None,
    log_filename: str = "factoryguard.log",
) -> logging.Logger:
    """Configure root FactoryGuard logger with console and optional rotating file output."""
    logger = logging.getLogger("factoryguard")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if getattr(logger, _CONFIGURED_HANDLERS_KEY, False):
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(stream=sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / log_filename,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    setattr(logger, _CONFIGURED_HANDLERS_KEY, True)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'factoryguard' namespace."""
    if not name.startswith("factoryguard"):
        return logging.getLogger(f"factoryguard.{name}")
    return logging.getLogger(name)
