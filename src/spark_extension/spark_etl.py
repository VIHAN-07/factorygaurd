"""Optional PySpark ETL extension demonstrating equivalent FactoryGuard transforms.

Note on Scale & Honesty:
    The UCI AI4I 2020 dataset contains 10,000 rows (~0.5 MB on disk).
    At this scale, Pandas is markedly faster than PySpark because JVM startup
    and Spark task-scheduling overhead dominate execution time.
    This module illustrates how the exact same schema, filtering, feature
    engineering, and aggregation logic translates to PySpark for genuinely
    large-scale multi-gigabyte industrial datasets (e.g., millions of rows/day).

Usage (requires Java 11/17 and ``pip install pyspark``):
    python -m src.spark_extension.spark_etl
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.ingestion.ingest import ingest_csv
from src.logging_config import get_logger, setup_logging
from src.processing.clean import clean_observations
from src.processing.features import TOOL_WEAR_REFERENCE_MIN, engineer_features
from src.processing.validate import validate_dataframe

LOGGER = get_logger("spark_extension.spark_etl")


def run_pandas_reference(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Run equivalent Pandas transformation + product-type aggregation and time it."""
    t0 = time.perf_counter()
    ing = ingest_csv(csv_path, is_simulated=False)
    val = validate_dataframe(ing.dataframe, run_id=ing.run_id)
    cleaned = clean_observations(val.valid_df)
    featured = engineer_features(cleaned)
    agg = (
        featured.groupby("product_type", as_index=False)
        .agg(
            observations=("udi", "count"),
            failures=("actual_failure", "sum"),
            avg_temp_diff_k=("temp_diff_k", "mean"),
            avg_mechanical_power_w=("mechanical_power_w", "mean"),
            avg_overstrain=("overstrain_proxy_min_nm", "mean"),
        )
        .sort_values("product_type")
        .reset_index(drop=True)
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return featured, agg, elapsed_ms


def run_pyspark_equivalent(csv_path: Path) -> tuple[pd.DataFrame, float]:
    """Run equivalent schema, validation filter, feature engineering, and aggregation in PySpark."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

    spark = (
        SparkSession.builder.appName("FactoryGuardSparkETL")
        .master("local[*]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        t0 = time.perf_counter()
        # Explicit schema definition matching canonical UCI AI4I 2020 columns
        raw_schema = StructType(
            [
                StructField("UID", IntegerType(), True),
                StructField("Product ID", StringType(), True),
                StructField("Type", StringType(), True),
                StructField("Air temperature", DoubleType(), True),
                StructField("Process temperature", DoubleType(), True),
                StructField("Rotational speed", DoubleType(), True),
                StructField("Torque", DoubleType(), True),
                StructField("Tool wear", DoubleType(), True),
                StructField("Machine failure", IntegerType(), True),
                StructField("TWF", IntegerType(), True),
                StructField("HDF", IntegerType(), True),
                StructField("PWF", IntegerType(), True),
                StructField("OSF", IntegerType(), True),
                StructField("RNF", IntegerType(), True),
            ]
        )

        df = spark.read.option("header", "true").schema(raw_schema).csv(str(csv_path))
        canonical = (
            df.withColumnRenamed("UID", "udi")
            .withColumnRenamed("Product ID", "product_id")
            .withColumnRenamed("Type", "product_type")
            .withColumnRenamed("Air temperature", "air_temperature_k")
            .withColumnRenamed("Process temperature", "process_temperature_k")
            .withColumnRenamed("Rotational speed", "rotational_speed_rpm")
            .withColumnRenamed("Torque", "torque_nm")
            .withColumnRenamed("Tool wear", "tool_wear_min")
            .withColumnRenamed("Machine failure", "actual_failure")
        )

        # Filtering equivalent to critical validity checks + UDI deduplication
        valid = (
            canonical.filter(
                F.col("udi").isNotNull()
                & F.col("product_type").isin("L", "M", "H")
                & (F.col("rotational_speed_rpm") >= 0)
                & (F.col("torque_nm") >= 0)
                & (F.col("tool_wear_min") >= 0)
            )
            .dropDuplicates(["udi"])
        )

        # Identical physics-based feature transformations
        rpm_to_rad = (2.0 * math.pi) / 60.0
        featured = (
            valid.withColumn("temp_diff_k", F.col("process_temperature_k") - F.col("air_temperature_k"))
            .withColumn("angular_velocity_rad_s", F.col("rotational_speed_rpm") * F.lit(rpm_to_rad))
            .withColumn("mechanical_power_w", F.col("torque_nm") * F.col("angular_velocity_rad_s"))
            .withColumn("tool_wear_norm", F.col("tool_wear_min") / F.lit(TOOL_WEAR_REFERENCE_MIN))
            .withColumn("overstrain_proxy_min_nm", F.col("tool_wear_min") * F.col("torque_nm"))
        )

        # Equivalent grouping & aggregation
        agg_spark = (
            featured.groupBy("product_type")
            .agg(
                F.count("udi").alias("observations"),
                F.sum("actual_failure").alias("failures"),
                F.avg("temp_diff_k").alias("avg_temp_diff_k"),
                F.avg("mechanical_power_w").alias("avg_mechanical_power_w"),
                F.avg("overstrain_proxy_min_nm").alias("avg_overstrain"),
            )
            .orderBy("product_type")
        )
        agg_pd = agg_spark.toPandas()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return agg_pd, elapsed_ms
    finally:
        spark.stop()


def compare_aggregations(pandas_agg: pd.DataFrame, spark_agg: pd.DataFrame) -> bool:
    """Verify numerical parity between Pandas and PySpark summary outputs."""
    merged = pandas_agg.merge(spark_agg, on="product_type", suffixes=("_pd", "_sp"))
    if len(merged) != len(pandas_agg):
        return False
    for col in ("observations", "failures"):
        if not (merged[f"{col}_pd"].astype(int) == merged[f"{col}_sp"].astype(int)).all():
            return False
    for col in ("avg_temp_diff_k", "avg_mechanical_power_w", "avg_overstrain"):
        diffs = (merged[f"{col}_pd"].astype(float) - merged[f"{col}_sp"].astype(float)).abs()
        if (diffs > 1e-6).any():
            return False
    return True


def main() -> int:
    cfg = load_config()
    setup_logging(level=cfg.log_level, log_dir=cfg.paths.logs_dir)
    csv_path = cfg.paths.raw_dataset_path

    if not csv_path.exists():
        LOGGER.error("Raw dataset missing at %s. Run `python scripts/download_data.py` first.", csv_path)
        return 1

    _, pd_agg, pd_ms = run_pandas_reference(csv_path)
    LOGGER.info("Pandas reference completed in %.1f ms:\n%s", pd_ms, pd_agg.to_string(index=False))

    try:
        sp_agg, sp_ms = run_pyspark_equivalent(csv_path)
    except ImportError:
        LOGGER.warning(
            "PySpark is not installed in this environment (optional extension). "
            "Install Java 11/17 + `pip install pyspark` to execute the Spark comparison."
        )
        return 0
    except Exception as exc:
        LOGGER.warning("PySpark execution unavailable (%s). Skipping Spark comparison.", exc)
        return 0

    matched = compare_aggregations(pd_agg, sp_agg)
    LOGGER.info("PySpark equivalent completed in %.1f ms (parity_match=%s):\n%s", sp_ms, matched, sp_agg.to_string(index=False))
    LOGGER.info(
        "Honesty note: 10,000 rows is far too small to demonstrate Spark's distributed "
        "scalability advantage; JVM/scheduling overhead makes Pandas faster at this scale."
    )
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
