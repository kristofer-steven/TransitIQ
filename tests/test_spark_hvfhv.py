"""Unit & reconciliation tests for HVFHV distributed ETL and DuckDB lakehouse views (Week 15)."""

from __future__ import annotations

from pathlib import Path

import duckdb

from data.ingestion.download_hvfhv import (
    LakehouseConfig,
    build_hvfhv_url,
    generate_synthetic_hvfhv_parquet,
)
from data.ingestion.spark_hvfhv import run_hvfhv_etl
from data.preprocessing.attach_hvfhv import attach_hvfhv_to_duckdb


def test_hvfhv_url_and_lakehouse_s3_config(monkeypatch) -> None:
    url = build_hvfhv_url("2024-06")
    assert url.endswith("/fhvhv_tripdata_2024-06.parquet")

    monkeypatch.setenv("TRANSITIQ_LAKEHOUSE_BACKEND", "s3")
    monkeypatch.setenv("TRANSITIQ_S3_BUCKET", "my-transitiq-bucket")
    lh = LakehouseConfig.from_env()
    assert lh.storage_backend == "s3"
    assert lh.raw_hvfhv_uri == "s3a://my-transitiq-bucket/raw/hvfhv"
    assert lh.curated_hvfhv_uri == "s3a://my-transitiq-bucket/curated/hvfhv"


def test_hvfhv_etl_normalization_quarantine_and_reconciliation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    curated_dir = tmp_path / "curated"
    quar_dir = tmp_path / "quarantine"
    agg_dir = tmp_path / "agg"

    generate_synthetic_hvfhv_parquet(
        raw_dir, year_month="2024-01", num_rows=2000, invalid_ratio=0.05, seed=1
    )
    generate_synthetic_hvfhv_parquet(
        raw_dir, year_month="2024-02", num_rows=2000, invalid_ratio=0.05, seed=2
    )

    metrics = run_hvfhv_etl(
        raw_dir=raw_dir,
        curated_dir=curated_dir,
        quarantine_dir=quar_dir,
        agg_dir=agg_dir,
        engine="auto",
    )

    assert metrics.raw_rows == 4000
    assert metrics.reconciled is True
    assert metrics.raw_rows == metrics.clean_rows + metrics.quarantine_rows
    assert metrics.quarantine_rows > 0
    assert set(metrics.quarantine_breakdown.keys()) == {
        "invalid_timestamp",
        "invalid_duration",
        "invalid_distance",
        "negative_fare",
    }
    assert metrics.partitions_written == ["2024-01", "2024-02"]
    assert (curated_dir / "year_month=2024-01").is_dir()
    assert (curated_dir / "year_month=2024-02").is_dir()
    assert (agg_dir / "agg_hvfhv_zone_hourly_demand.parquet").is_file()


def test_attach_hvfhv_federated_view_and_materialized_table(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    curated_dir = tmp_path / "curated"
    quar_dir = tmp_path / "quarantine"
    agg_dir = tmp_path / "agg"

    generate_synthetic_hvfhv_parquet(
        raw_dir, year_month="2024-03", num_rows=1000, invalid_ratio=0.04, seed=3
    )
    metrics = run_hvfhv_etl(
        raw_dir=raw_dir,
        curated_dir=curated_dir,
        quarantine_dir=quar_dir,
        agg_dir=agg_dir,
        engine="auto",
    )

    # Mode 1: Federated Hive-partitioned view
    db_view = tmp_path / "view.duckdb"
    summary_v = attach_hvfhv_to_duckdb(
        db_path=db_view,
        curated_dir=curated_dir,
        agg_dir=agg_dir,
        materialize=False,
    )
    assert summary_v["mode"] == "federated_view"
    assert summary_v["fact_hvfhv_trips_rows"] == metrics.clean_rows
    assert summary_v["partitions"] == ["2024-03"]

    conn = duckdb.connect(str(db_view))
    providers = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT service_provider FROM fact_hvfhv_trips WHERE year_month = '2024-03';"
        ).fetchall()
    }
    conn.close()
    assert "Uber" in providers
    assert "Lyft" in providers

    # Mode 2: Materialized DuckDB tables (compatible with enable_external_access=false)
    db_mat = tmp_path / "mat.duckdb"
    summary_m = attach_hvfhv_to_duckdb(
        db_path=db_mat,
        curated_dir=curated_dir,
        agg_dir=agg_dir,
        materialize=True,
    )
    assert summary_m["mode"] == "materialized_table"
    assert summary_m["fact_hvfhv_trips_rows"] == metrics.clean_rows
    assert summary_m["agg_hvfhv_zone_hourly_demand_rows"] > 0
