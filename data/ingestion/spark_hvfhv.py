"""Distributed PySpark ETL & Data Quality pipeline for NYC TLC HVFHV (400M+ rows, §7.1 & §8 PRD).

Executes on Apache Spark (`pyspark>=3.5.0`) when installed (local cluster, EMR, or Databricks),
with an automatic schema-identical Polars vectorized fallback for lightweight CI/dev environments.

Core guarantees:
  1. Maps HVFHS license codes (HV0003=Uber, HV0005=Lyft, HV0002=Juno, HV0004=Via).
  2. Normalizes schema to align with TransitIQ's star schema (`pu_zone_id`, `do_zone_id`, etc.).
  3. Enforces 4-rule distributed Data Quality quarantine with exact `raw == clean + quarantine`.
  4. Writes Hive-partitioned curated Parquet (`year_month=YYYY-MM/`) + hourly zone aggregate.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import polars as pl

from data.ingestion.download_hvfhv import HVFHV_LICENSE_MAP, LakehouseConfig

logger = logging.getLogger(__name__)

EngineType = Literal["auto", "spark", "polars"]


@dataclass
class HVFHVETLMetrics:
    """Reconciliation, throughput, and compression telemetry for an HVFHV ETL run."""

    engine_used: str
    raw_rows: int
    clean_rows: int
    quarantine_rows: int
    reconciled: bool
    elapsed_seconds: float
    throughput_rows_per_sec: float
    raw_size_bytes: int
    curated_size_bytes: int
    compression_ratio: float
    quarantine_breakdown: dict[str, int]
    partitions_written: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*.parquet") if p.is_file())


def _is_pyspark_available() -> bool:
    try:
        import pyspark  # noqa: F401

        return True
    except ImportError:
        return False


def _run_spark_etl(
    raw_dir: Path,
    curated_dir: Path,
    quarantine_dir: Path,
    agg_dir: Path,
    *,
    master: str = "local[2]",
) -> HVFHVETLMetrics:
    """Execute distributed HVFHV ETL using PySpark DataFrame API."""
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    raw_size = _dir_size_bytes(raw_dir)

    spark = (
        SparkSession.builder.appName("TransitIQ-HVFHV-ETL")
        .master(master)
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    try:
        raw_df = spark.read.parquet(str(raw_dir / "*.parquet"))
        raw_rows = raw_df.count()

        provider_expr = (
            F.when(F.col("hvfhs_license_num") == "HV0003", F.lit("Uber"))
            .when(F.col("hvfhs_license_num") == "HV0005", F.lit("Lyft"))
            .when(F.col("hvfhs_license_num") == "HV0002", F.lit("Juno"))
            .when(F.col("hvfhs_license_num") == "HV0004", F.lit("Via"))
            .otherwise(F.lit("Other"))
        )

        normalized = raw_df.select(
            F.col("hvfhs_license_num").cast("string").alias("hvfhs_license_num"),
            provider_expr.alias("service_provider"),
            F.col("pickup_datetime").cast("timestamp").alias("pickup_ts"),
            F.col("dropoff_datetime").cast("timestamp").alias("dropoff_ts"),
            F.col("PULocationID").cast("int").alias("pu_zone_id"),
            F.col("DOLocationID").cast("int").alias("do_zone_id"),
            F.col("trip_miles").cast("double").alias("trip_distance_mi"),
            F.col("base_passenger_fare").cast("double").alias("fare_amount"),
            F.coalesce(F.col("tips").cast("double"), F.lit(0.0)).alias("tip_amount"),
            F.coalesce(F.col("driver_pay").cast("double"), F.lit(0.0)).alias("driver_pay"),
        ).withColumn(
            "duration_sec",
            (F.unix_timestamp("dropoff_ts") - F.unix_timestamp("pickup_ts")).cast("long"),
        ).withColumn(
            "year_month",
            F.date_format("pickup_ts", "yyyy-MM"),
        )

        # 4-rule distributed quarantine classification
        dq_reason = (
            F.when(
                F.col("pickup_ts").isNull()
                | F.col("dropoff_ts").isNull()
                | (F.col("dropoff_ts") <= F.col("pickup_ts")),
                F.lit("invalid_timestamp"),
            )
            .when(
                (F.col("duration_sec") <= 0) | (F.col("duration_sec") > 86400),
                F.lit("invalid_duration"),
            )
            .when(
                F.col("trip_distance_mi").isNull()
                | (F.col("trip_distance_mi") <= 0.0)
                | (F.col("trip_distance_mi") > 200.0),
                F.lit("invalid_distance"),
            )
            .when(
                F.col("fare_amount").isNull() | (F.col("fare_amount") < 0.0),
                F.lit("negative_fare"),
            )
            .otherwise(F.lit(None))
        )

        tagged = normalized.withColumn("quarantine_reason", dq_reason).cache()
        clean_df = tagged.filter(F.col("quarantine_reason").isNull()).drop("quarantine_reason")
        quar_df = tagged.filter(F.col("quarantine_reason").isNotNull())

        clean_rows = clean_df.count()
        quarantine_rows = quar_df.count()
        breakdown_rows = quar_df.groupBy("quarantine_reason").count().collect()
        breakdown = {str(r["quarantine_reason"]): int(r["count"]) for r in breakdown_rows}

        curated_dir.mkdir(parents=True, exist_ok=True)
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        agg_dir.mkdir(parents=True, exist_ok=True)

        clean_df.write.mode("overwrite").partitionBy("year_month").parquet(str(curated_dir))
        if quarantine_rows > 0:
            quar_df.write.mode("overwrite").parquet(str(quarantine_dir))

        agg_df = (
            clean_df.withColumn("hour_ts", F.date_trunc("hour", F.col("pickup_ts")))
            .groupBy("pu_zone_id", "service_provider", "hour_ts", "year_month")
            .agg(
                F.count("*").alias("pickups"),
                F.avg("fare_amount").alias("avg_fare"),
                F.avg("trip_distance_mi").alias("avg_distance_mi"),
                F.avg("tip_amount").alias("avg_tip"),
            )
            .withColumnRenamed("pu_zone_id", "zone_id")
        )
        agg_df.write.mode("overwrite").parquet(str(agg_dir))

        partitions = sorted(
            p.name.replace("year_month=", "")
            for p in curated_dir.glob("year_month=*")
            if p.is_dir()
        )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        curated_size = _dir_size_bytes(curated_dir)
        return HVFHVETLMetrics(
            engine_used="pyspark",
            raw_rows=raw_rows,
            clean_rows=clean_rows,
            quarantine_rows=quarantine_rows,
            reconciled=(raw_rows == clean_rows + quarantine_rows),
            elapsed_seconds=round(elapsed, 4),
            throughput_rows_per_sec=round(raw_rows / elapsed, 2),
            raw_size_bytes=raw_size,
            curated_size_bytes=curated_size,
            compression_ratio=round(raw_size / max(curated_size, 1), 3),
            quarantine_breakdown=breakdown,
            partitions_written=partitions,
        )
    finally:
        spark.stop()


def _run_polars_etl(
    raw_dir: Path,
    curated_dir: Path,
    quarantine_dir: Path,
    agg_dir: Path,
) -> HVFHVETLMetrics:
    """Schema-identical vectorized Polars fallback for environments without PySpark/JVM."""
    t0 = time.perf_counter()
    parquet_files = sorted(raw_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No HVFHV Parquet files found in {raw_dir}")

    raw_size = _dir_size_bytes(raw_dir)
    raw_df = pl.concat([pl.read_parquet(p) for p in parquet_files], how="vertical_relaxed")
    raw_rows = raw_df.height

    normalized = raw_df.select(
        pl.col("hvfhs_license_num").cast(pl.Utf8).alias("hvfhs_license_num"),
        pl.col("hvfhs_license_num")
        .cast(pl.Utf8)
        .replace_strict(HVFHV_LICENSE_MAP, default="Other", return_dtype=pl.Utf8)
        .alias("service_provider"),
        pl.col("pickup_datetime").cast(pl.Datetime).alias("pickup_ts"),
        pl.col("dropoff_datetime").cast(pl.Datetime).alias("dropoff_ts"),
        pl.col("PULocationID").cast(pl.Int32).alias("pu_zone_id"),
        pl.col("DOLocationID").cast(pl.Int32).alias("do_zone_id"),
        pl.col("trip_miles").cast(pl.Float64).alias("trip_distance_mi"),
        pl.col("base_passenger_fare").cast(pl.Float64).alias("fare_amount"),
        pl.col("tips").cast(pl.Float64).fill_null(0.0).alias("tip_amount"),
        pl.col("driver_pay").cast(pl.Float64).fill_null(0.0).alias("driver_pay"),
    ).with_columns(
        ((pl.col("dropoff_ts") - pl.col("pickup_ts")).dt.total_seconds())
        .cast(pl.Int64)
        .alias("duration_sec"),
        pl.col("pickup_ts").dt.strftime("%Y-%m").alias("year_month"),
    )

    dq_reason_expr = (
        pl.when(
            pl.col("pickup_ts").is_null()
            | pl.col("dropoff_ts").is_null()
            | (pl.col("dropoff_ts") <= pl.col("pickup_ts"))
        )
        .then(pl.lit("invalid_timestamp"))
        .when((pl.col("duration_sec") <= 0) | (pl.col("duration_sec") > 86400))
        .then(pl.lit("invalid_duration"))
        .when(
            pl.col("trip_distance_mi").is_null()
            | (pl.col("trip_distance_mi") <= 0.0)
            | (pl.col("trip_distance_mi") > 200.0)
        )
        .then(pl.lit("invalid_distance"))
        .when(pl.col("fare_amount").is_null() | (pl.col("fare_amount") < 0.0))
        .then(pl.lit("negative_fare"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("quarantine_reason")
    )

    tagged = normalized.with_columns(dq_reason_expr)
    clean_df = tagged.filter(pl.col("quarantine_reason").is_null()).drop("quarantine_reason")
    quar_df = tagged.filter(pl.col("quarantine_reason").is_not_null())

    clean_rows = clean_df.height
    quarantine_rows = quar_df.height

    breakdown: dict[str, int] = {}
    if quarantine_rows > 0:
        counts = quar_df.group_by("quarantine_reason").len()
        for row in counts.to_dicts():
            breakdown[str(row["quarantine_reason"])] = int(row["len"])

    # Write Hive-partitioned Parquet: curated_dir/year_month=YYYY-MM/part-00000.parquet
    curated_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    partitions: list[str] = []
    for ym_key, part_df in clean_df.group_by("year_month", maintain_order=True):
        ym = str(ym_key[0]) if isinstance(ym_key, tuple) else str(ym_key)
        part_dir = curated_dir / f"year_month={ym}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part_df.drop("year_month").write_parquet(
            part_dir / "part-00000.parquet",
            compression="zstd",
        )
        partitions.append(ym)

    if quarantine_rows > 0:
        quar_df.write_parquet(quarantine_dir / "quarantine.parquet", compression="zstd")

    agg_df = (
        clean_df.with_columns(pl.col("pickup_ts").dt.truncate("1h").alias("hour_ts"))
        .group_by(["pu_zone_id", "service_provider", "hour_ts", "year_month"])
        .agg(
            pl.len().cast(pl.Int64).alias("pickups"),
            pl.col("fare_amount").mean().alias("avg_fare"),
            pl.col("trip_distance_mi").mean().alias("avg_distance_mi"),
            pl.col("tip_amount").mean().alias("avg_tip"),
        )
        .rename({"pu_zone_id": "zone_id"})
        .sort(["hour_ts", "zone_id", "service_provider"])
    )
    agg_df.write_parquet(agg_dir / "agg_hvfhv_zone_hourly_demand.parquet", compression="zstd")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    curated_size = _dir_size_bytes(curated_dir)
    return HVFHVETLMetrics(
        engine_used="polars_fallback",
        raw_rows=raw_rows,
        clean_rows=clean_rows,
        quarantine_rows=quarantine_rows,
        reconciled=(raw_rows == clean_rows + quarantine_rows),
        elapsed_seconds=round(elapsed, 4),
        throughput_rows_per_sec=round(raw_rows / elapsed, 2),
        raw_size_bytes=raw_size,
        curated_size_bytes=curated_size,
        compression_ratio=round(raw_size / max(curated_size, 1), 3),
        quarantine_breakdown=breakdown,
        partitions_written=sorted(partitions),
    )


def run_hvfhv_etl(
    *,
    raw_dir: Path | None = None,
    curated_dir: Path | None = None,
    quarantine_dir: Path | None = None,
    agg_dir: Path | None = None,
    engine: EngineType = "auto",
    spark_master: str = "local[2]",
) -> HVFHVETLMetrics:
    """Run the HVFHV ETL & Data Quality pipeline via PySpark (or Polars fallback)."""
    lh = LakehouseConfig.from_env()
    in_raw = raw_dir or Path(lh.raw_hvfhv_uri)
    out_curated = curated_dir or Path(lh.curated_hvfhv_uri)
    out_quar = quarantine_dir or Path(lh.quarantine_hvfhv_uri)
    out_agg = agg_dir or Path(lh.agg_hvfhv_uri)

    use_spark = engine == "spark" or (engine == "auto" and _is_pyspark_available())
    if use_spark:
        return _run_spark_etl(
            in_raw,
            out_curated,
            out_quar,
            out_agg,
            master=spark_master,
        )
    return _run_polars_etl(in_raw, out_curated, out_quar, out_agg)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run HVFHV distributed ETL & DQ pipeline.")
    parser.add_argument("--engine", choices=["auto", "spark", "polars"], default="auto")
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    metrics = run_hvfhv_etl(engine=args.engine, spark_master=args.master)
    logger.info("HVFHV ETL complete: %s", metrics.to_dict())


if __name__ == "__main__":
    main()
