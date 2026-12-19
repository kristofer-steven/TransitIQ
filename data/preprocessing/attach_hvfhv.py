"""Attach Hive-partitioned curated HVFHV Parquet datasets to DuckDB (§7.1, §8 PRD).

Supports two modes:
  1. `materialize=True` (default): loads curated HVFHV tables into DuckDB so hardened
     read-only queries (`enable_external_access=false`) can join Yellow/Green + Uber/Lyft
     with zero external file access at query time.
  2. `materialize=False`: creates federated DuckDB views with `hive_partitioning=true`
     directly over `year_month=YYYY-MM/*.parquet` for partition-pruned lakehouse queries.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import duckdb

from data.ingestion.config import settings
from data.ingestion.download_hvfhv import LakehouseConfig

logger = logging.getLogger(__name__)


def attach_hvfhv_to_duckdb(
    *,
    db_path: Path | None = None,
    curated_dir: Path | None = None,
    agg_dir: Path | None = None,
    materialize: bool = True,
) -> dict[str, Any]:
    """Register `fact_hvfhv_trips` and `agg_hvfhv_zone_hourly_demand` in DuckDB."""
    lh = LakehouseConfig.from_env()
    target_db = db_path or settings.duckdb_path
    curated = curated_dir or Path(lh.curated_hvfhv_uri)
    agg = agg_dir or Path(lh.agg_hvfhv_uri)

    curated_glob = (curated / "year_month=*" / "*.parquet").as_posix()
    agg_glob = (agg / "*.parquet").as_posix()

    if not list(curated.glob("year_month=*/*.parquet")):
        raise FileNotFoundError(
            f"No Hive-partitioned curated HVFHV Parquet files found under {curated}"
        )
    if not list(agg.glob("*.parquet")):
        raise FileNotFoundError(f"No HVFHV aggregate Parquet files found under {agg}")

    target_db.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(target_db))
    try:
        if materialize:
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE fact_hvfhv_trips AS
                SELECT * FROM read_parquet('{curated_glob}', hive_partitioning=true);
                """
            )
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE agg_hvfhv_zone_hourly_demand AS
                SELECT * FROM read_parquet('{agg_glob}');
                """
            )
            mode = "materialized_table"
        else:
            conn.execute(
                f"""
                CREATE OR REPLACE VIEW fact_hvfhv_trips AS
                SELECT * FROM read_parquet('{curated_glob}', hive_partitioning=true);
                """
            )
            conn.execute(
                f"""
                CREATE OR REPLACE VIEW agg_hvfhv_zone_hourly_demand AS
                SELECT * FROM read_parquet('{agg_glob}');
                """
            )
            mode = "federated_view"

        fact_rows = int(conn.execute("SELECT COUNT(*) FROM fact_hvfhv_trips;").fetchone()[0])
        agg_rows = int(
            conn.execute("SELECT COUNT(*) FROM agg_hvfhv_zone_hourly_demand;").fetchone()[0]
        )
        part_rows = conn.execute(
            "SELECT DISTINCT year_month FROM fact_hvfhv_trips ORDER BY year_month;"
        ).fetchall()
        partitions = [str(r[0]) for r in part_rows]

        return {
            "db_path": str(target_db),
            "mode": mode,
            "fact_hvfhv_trips_rows": fact_rows,
            "agg_hvfhv_zone_hourly_demand_rows": agg_rows,
            "partitions": partitions,
        }
    finally:
        conn.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Attach curated HVFHV Parquet to DuckDB.")
    parser.add_argument(
        "--views-only",
        action="store_true",
        help="Create federated Parquet views instead of materialized DuckDB tables.",
    )
    args = parser.parse_args()
    summary = attach_hvfhv_to_duckdb(materialize=not args.views_only)
    logger.info("HVFHV attached to DuckDB: %s", summary)


if __name__ == "__main__":
    main()
