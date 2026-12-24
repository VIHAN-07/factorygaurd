"""Download the official UCI AI4I 2020 Predictive Maintenance Dataset (ID 601).

Strategy:
1. Primary: Fetch via the official ``ucimlrepo`` package.
2. Fallback: Download the CSV directly from the UCI static public endpoint.
3. Manual: If both fail (e.g., offline environment), print clear instructions
   to place the downloaded CSV at ``data/raw/ai4i2020.csv``.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

# Allow running directly as `python scripts/download_data.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    UCI_DATASET_ID,
    UCI_DATASET_NAME,
    UCI_DATASET_URL,
    UCI_FALLBACK_CSV_URL,
    load_config,
)
from src.logging_config import get_logger, setup_logging

LOGGER = get_logger("scripts.download_data")


def _combine_ucimlrepo_frames(dataset: object) -> pd.DataFrame:
    """Combine ids, features, and targets from a ucimlrepo dataset object."""
    data_container = getattr(dataset, "data")
    parts: list[pd.DataFrame] = []
    for attr in ("ids", "features", "targets"):
        frame = getattr(data_container, attr, None)
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            parts.append(frame.reset_index(drop=True))
    if not parts:
        raise ValueError("ucimlrepo returned an empty dataset payload.")

    combined = pd.concat(parts, axis=1)
    # Remove any duplicate column names while keeping first occurrence
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined


def download_via_ucimlrepo(output_path: Path) -> pd.DataFrame:
    """Fetch dataset using ``ucimlrepo`` and persist to CSV."""
    from ucimlrepo import fetch_ucirepo

    LOGGER.info("Fetching '%s' (UCI ID %s) via ucimlrepo...", UCI_DATASET_NAME, UCI_DATASET_ID)
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    df = _combine_ucimlrepo_frames(dataset)
    if len(df) < 1000:
        raise ValueError(f"Unexpectedly small dataset returned ({len(df)} rows).")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    LOGGER.info("Saved %d rows x %d columns to %s", len(df), len(df.columns), output_path)
    return df


def download_via_https_fallback(output_path: Path, timeout_seconds: int = 30) -> pd.DataFrame:
    """Download the official CSV directly via HTTPS as a fallback."""
    LOGGER.info("Attempting HTTPS fallback download from %s", UCI_FALLBACK_CSV_URL)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".csv.tmp")
    req = urllib.request.Request(
        UCI_FALLBACK_CSV_URL,
        headers={"User-Agent": "FactoryGuard/1.0 (+educational-portfolio-project)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            payload = response.read()
        if len(payload) < 100_000:
            raise ValueError(
                f"Downloaded payload too small ({len(payload)} bytes); refusing to overwrite."
            )
        temp_path.write_bytes(payload)
        df = pd.read_csv(temp_path)
        if len(df) < 1000 or len(df.columns) < 8:
            raise ValueError(
                f"Downloaded CSV failed basic shape sanity check: {df.shape}"
            )
        temp_path.replace(output_path)
        LOGGER.info("Fallback download saved %d rows x %d columns to %s", *df.shape, output_path)
        return df
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def inspect_dataframe(df: pd.DataFrame) -> None:
    """Log verified schema, data types, shape, and missingness summary."""
    LOGGER.info("Dataset shape: %d rows x %d columns", df.shape[0], df.shape[1])
    LOGGER.info("Actual columns:")
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        LOGGER.info("  - %-28s dtype=%-10s nulls=%d", col, str(df[col].dtype), null_count)


def _print_manual_instructions(output_path: Path) -> None:
    """Emit actionable instructions if automatic downloading is unavailable."""
    message = (
        "\nAutomatic download failed. Manual fallback instructions:\n"
        f"  1. Visit: {UCI_DATASET_URL}\n"
        "  2. Download the dataset CSV file (ai4i2020.csv).\n"
        f"  3. Place it at: {output_path}\n"
        "  4. Re-run: python scripts/download_data.py\n"
    )
    LOGGER.error(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official UCI AI4I 2020 Predictive Maintenance Dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination CSV path (defaults to data/raw/ai4i2020.csv).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the destination CSV already exists.",
    )
    return parser.parse_args()


def main() -> int:
    config = load_config()
    setup_logging(level=config.log_level, log_dir=config.paths.logs_dir)
    args = parse_args()
    output_path: Path = args.output or config.paths.raw_dataset_path

    if output_path.exists() and not args.force:
        LOGGER.info("Dataset already exists at %s (use --force to re-download).", output_path)
        df = pd.read_csv(output_path)
        inspect_dataframe(df)
        return 0

    try:
        df = download_via_ucimlrepo(output_path)
        inspect_dataframe(df)
        return 0
    except Exception as exc:
        LOGGER.warning("ucimlrepo download failed (%s). Trying HTTPS fallback...", exc)

    try:
        df = download_via_https_fallback(output_path)
        inspect_dataframe(df)
        return 0
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        LOGGER.warning("HTTPS fallback download failed (%s).", exc)
        _print_manual_instructions(output_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
