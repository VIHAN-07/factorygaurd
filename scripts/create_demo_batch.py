"""Generate a clearly labelled SIMULATED incoming batch for incremental ETL demos.

Never modifies the official UCI dataset (`data/raw/ai4i2020.csv`).
Creates synthetic rows with fresh UDI values (> 10000) containing:
- Normal operating observations (unlabelled, simulating unseen arrivals)
- Extreme / unusual operating observations (triggers WARNING, retained)
- Deliberately invalid / corrupt observations (triggers CRITICAL, quarantined)
- One duplicate UDI within the batch (triggers DUPLICATE_UDI quarantine)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.logging_config import get_logger, setup_logging

LOGGER = get_logger("scripts.create_demo_batch")


def build_simulated_batch(start_udi: int = 20001, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic demo batch exercising valid, warning, and quarantine paths."""
    rng = np.random.default_rng(seed)

    rows: list[dict[str, object]] = []
    # 1. 18 realistic normal simulated observations (unlabelled incoming batch)
    for i in range(18):
        ptype = str(rng.choice(["L", "M", "H"], p=[0.6, 0.3, 0.1]))
        air_t = round(float(rng.normal(300.0, 1.8)), 1)
        proc_t = round(float(air_t + rng.normal(10.0, 0.9)), 1)
        rpm = int(round(float(rng.normal(1520, 150))))
        torque = round(max(12.0, float(rng.normal(40.0, 8.5))), 1)
        wear = int(round(float(rng.uniform(5, 210))))
        rows.append(
            {
                "UDI": start_udi + i,
                "Product ID": f"{ptype}SIM{start_udi + i}",
                "Type": ptype,
                "Air temperature [K]": air_t,
                "Process temperature [K]": proc_t,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
            }
        )

    # 2. 3 unusual high-stress observations (retained with WARNING or high risk score)
    stress_rows = [
        (start_udi + 18, "LSIM_STRESS1", "L", 304.2, 311.5, 1310, 68.5, 232),
        (start_udi + 19, "LSIM_STRESS2", "L", 303.8, 310.9, 1295, 74.2, 245),
        (start_udi + 20, "MSIM_STRESS3", "M", 302.1, 312.8, 2980, 88.5, 272),  # triggers WARNING
    ]
    for udi, pid, ptype, air_t, proc_t, rpm, torque, wear in stress_rows:
        rows.append(
            {
                "UDI": udi,
                "Product ID": pid,
                "Type": ptype,
                "Air temperature [K]": air_t,
                "Process temperature [K]": proc_t,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
            }
        )

    # 3. 4 deliberately invalid observations (CRITICAL -> quarantined) + 1 duplicate UDI
    invalid_rows = [
        # Negative rotational speed
        (start_udi + 21, "LSIM_BAD_RPM", "L", 300.0, 310.0, -450, 40.0, 100),
        # Negative torque
        (start_udi + 22, "MSIM_BAD_TRQ", "M", 300.2, 310.1, 1500, -12.5, 90),
        # Invalid product category
        (start_udi + 23, "XSIM_BAD_CAT", "X", 299.8, 309.9, 1520, 41.0, 80),
        # Missing air temperature
        (start_udi + 24, "HSIM_MISSING", "H", np.nan, 310.0, 1500, 38.0, 50),
        # Duplicate UDI inside same batch
        (start_udi, "LSIM_DUP_UDI", "L", 300.1, 310.2, 1510, 39.5, 40),
    ]
    for udi, pid, ptype, air_t, proc_t, rpm, torque, wear in invalid_rows:
        rows.append(
            {
                "UDI": udi,
                "Product ID": pid,
                "Type": ptype,
                "Air temperature [K]": air_t,
                "Process temperature [K]": proc_t,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
            }
        )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a simulated incoming batch CSV for testing FactoryGuard ETL."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (defaults to data/raw/simulated_demo_batch.csv).",
    )
    parser.add_argument("--start-udi", type=int, default=20001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)
    args = parse_args()

    out_path = args.output or (cfg.paths.raw_dir / "simulated_demo_batch.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = build_simulated_batch(start_udi=args.start_udi, seed=args.seed)
    df.to_csv(out_path, index=False)
    LOGGER.info(
        "Created SIMULATED demo batch (%d rows: 18 normal, 3 high-stress, 4 corrupt, 1 dup UDI) at %s",
        len(df),
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
