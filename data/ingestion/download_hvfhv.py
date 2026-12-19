"""Idempotent NYC TLC HVFHV (Uber/Lyft) Parquet downloader & Lakehouse storage config (§7.1 PRD)."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import polars as pl

from data.ingestion.config import IngestionSettings, settings
from data.ingestion.download_tlc import (
    CHUNK_SIZE_BYTES,
    SAMPLE_MONTHS,
    DownloadResult,
    build_month_range,
    is_valid_parquet,
    validate_year_month,
)

logger = logging.getLogger(__name__)

HVFHV_LICENSE_MAP: dict[str, str] = {
    "HV0002": "Juno",
    "HV0003": "Uber",
    "HV0004": "Via",
    "HV0005": "Lyft",
}


@dataclass(frozen=True)
class LakehouseConfig:
    """Storage configuration supporting local filesystem or S3A lakehouse paths (§8 PRD)."""

    storage_backend: Literal["local", "s3"] = "local"
    raw_hvfhv_uri: str = "data/raw/hvfhv"
    curated_hvfhv_uri: str = "data/processed/hvfhv_curated"
    quarantine_hvfhv_uri: str = "data/processed/hvfhv_quarantine"
    agg_hvfhv_uri: str = "data/processed/agg_hvfhv_zone_hourly_demand"

    @classmethod
    def from_env(cls, cfg: IngestionSettings = settings) -> LakehouseConfig:
        backend = os.getenv("TRANSITIQ_LAKEHOUSE_BACKEND", "local").lower()
        if backend == "s3":
            bucket = os.getenv("TRANSITIQ_S3_BUCKET", "transitiq-lakehouse")
            return cls(
                storage_backend="s3",
                raw_hvfhv_uri=f"s3a://{bucket}/raw/hvfhv",
                curated_hvfhv_uri=f"s3a://{bucket}/curated/hvfhv",
                quarantine_hvfhv_uri=f"s3a://{bucket}/quarantine/hvfhv",
                agg_hvfhv_uri=f"s3a://{bucket}/curated/agg_hvfhv_zone_hourly_demand",
            )
        return cls(
            storage_backend="local",
            raw_hvfhv_uri=str(cfg.raw_dir / "hvfhv"),
            curated_hvfhv_uri=str(cfg.processed_dir / "hvfhv_curated"),
            quarantine_hvfhv_uri=str(cfg.processed_dir / "hvfhv_quarantine"),
            agg_hvfhv_uri=str(cfg.processed_dir / "agg_hvfhv_zone_hourly_demand"),
        )


def build_hvfhv_url(year_month: str, base_url: str = settings.tlc_base_url) -> str:
    """Construct official NYC TLC CloudFront URL for an HVFHV monthly Parquet file."""
    ym = validate_year_month(year_month)
    return f"{base_url.rstrip('/')}/fhvhv_tripdata_{ym}.parquet"


def download_hvfhv_month(
    year_month: str,
    target_dir: Path,
    *,
    force: bool = False,
    cfg: IngestionSettings = settings,
) -> DownloadResult:
    """Download a single monthly HVFHV Parquet file with atomic rename and footer verification."""
    ym = validate_year_month(year_month)
    url = build_hvfhv_url(ym, base_url=cfg.tlc_base_url)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"fhvhv_tripdata_{ym}.parquet"

    if not force:
        valid, rows = is_valid_parquet(target_path)
        if valid:
            return DownloadResult(
                target_path=target_path,
                url=url,
                status="skipped",
                size_bytes=target_path.stat().st_size,
                num_rows=rows,
            )

    tmp_path = target_path.with_suffix(".parquet.part")
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE_BYTES):
                        fh.write(chunk)
        valid, rows = is_valid_parquet(tmp_path)
        if not valid:
            tmp_path.unlink(missing_ok=True)
            return DownloadResult(
                target_path=target_path,
                url=url,
                status="failed",
                error="Downloaded Parquet failed footer validation.",
            )
        tmp_path.replace(target_path)
        return DownloadResult(
            target_path=target_path,
            url=url,
            status="downloaded",
            size_bytes=target_path.stat().st_size,
            num_rows=rows,
        )
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        return DownloadResult(
            target_path=target_path,
            url=url,
            status="failed",
            error=str(exc),
        )


def download_hvfhv_dataset(
    mode: Literal["sample", "full"] = "sample",
    *,
    months: list[str] | None = None,
    target_dir: Path | None = None,
    force: bool = False,
    cfg: IngestionSettings = settings,
) -> list[DownloadResult]:
    """Download HVFHV monthly Parquet files in 'sample' (1 month) or 'full' (24 months) mode."""
    out_dir = target_dir or (cfg.raw_dir / "hvfhv")
    target_months = (
        [validate_year_month(m) for m in months]
        if months
        else (
            list(SAMPLE_MONTHS)
            if mode == "sample"
            else build_month_range(cfg.start_year, cfg.end_year)
        )
    )
    results: list[DownloadResult] = []
    for ym in target_months:
        res = download_hvfhv_month(ym, out_dir, force=force, cfg=cfg)
        logger.info("HVFHV %s -> %s (%s rows)", ym, res.status, res.num_rows)
        results.append(res)
    return results


def generate_synthetic_hvfhv_parquet(
    output_dir: Path,
    *,
    year_month: str = "2024-01",
    num_rows: int = 5000,
    invalid_ratio: float = 0.04,
    seed: int = 42,
) -> Path:
    """Create a realistic synthetic NYC TLC HVFHV Parquet file for offline ETL testing."""
    ym = validate_year_month(year_month)
    year, month = (int(p) for p in ym.split("-"))
    base_dt = datetime(year, month, 1, 0, 0, 0)

    rng = np.random.default_rng(seed)
    licenses = rng.choice(
        ["HV0003", "HV0005", "HV0002", "HV0004"],
        size=num_rows,
        p=[0.71, 0.27, 0.01, 0.01],
    )
    pu_zones = rng.choice([132, 138, 161, 162, 186, 230, 236, 237, 181, 7], size=num_rows)
    do_zones = rng.choice([132, 138, 161, 162, 186, 230, 236, 237, 181, 7], size=num_rows)

    offsets_sec = rng.integers(0, 27 * 86400, size=num_rows)
    trip_time = rng.integers(120, 3600, size=num_rows)
    pickup_dts = [base_dt + timedelta(seconds=int(s)) for s in offsets_sec]
    dropoff_dts = [
        pickup_dts[i] + timedelta(seconds=int(trip_time[i])) for i in range(num_rows)
    ]

    trip_miles = np.round(rng.uniform(0.5, 18.0, size=num_rows), 2)
    base_fare = np.round(6.0 + trip_miles * 2.4 + rng.uniform(0.0, 6.0, size=num_rows), 2)
    tips = np.round(np.where(rng.random(num_rows) < 0.35, base_fare * 0.15, 0.0), 2)
    driver_pay = np.round(base_fare * 0.72, 2)

    # Inject controlled DQ violations (~invalid_ratio)
    n_bad = max(1, int(num_rows * invalid_ratio))
    for idx in range(n_bad):
        kind = idx % 4
        if kind == 0:
            # Invalid timestamp: dropoff before pickup
            dropoff_dts[idx] = pickup_dts[idx] - timedelta(minutes=10)
        elif kind == 1:
            # Invalid distance <= 0
            trip_miles[idx] = 0.0
        elif kind == 2:
            # Negative fare
            base_fare[idx] = -12.5
        else:
            # Impossible duration > 24h
            dropoff_dts[idx] = pickup_dts[idx] + timedelta(hours=30)

    df = pl.DataFrame(
        {
            "hvfhs_license_num": licenses.tolist(),
            "pickup_datetime": pickup_dts,
            "dropoff_datetime": dropoff_dts,
            "PULocationID": pu_zones.astype(np.int32).tolist(),
            "DOLocationID": do_zones.astype(np.int32).tolist(),
            "trip_miles": trip_miles.tolist(),
            "trip_time": trip_time.astype(np.int64).tolist(),
            "base_passenger_fare": base_fare.tolist(),
            "tips": tips.tolist(),
            "driver_pay": driver_pay.tolist(),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"fhvhv_tripdata_{ym}.parquet"
    df.write_parquet(out_path, compression="zstd")
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Download NYC TLC HVFHV Parquet files.")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_hvfhv_dataset(mode=args.mode, force=args.force)


if __name__ == "__main__":
    main()
