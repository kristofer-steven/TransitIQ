"""Idempotent downloader and WGS84 GeoJSON converter for NYC TLC Taxi Zone polygons (§6 F-008)."""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import httpx

from data.ingestion.config import IngestionSettings, settings
from data.ingestion.download_tlc import stream_download_with_retry

logger = logging.getLogger(__name__)

TLC_TAXI_ZONES_ZIP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
DEFAULT_GEOJSON_FILENAME = "nyc_taxi_zones.geojson"


def convert_shapefile_to_wgs84_geojson(
    shp_path: Path,
    output_geojson_path: Path,
) -> Path:
    """Convert an EPSG:2263 NYC TLC taxi_zones.shp shapefile into EPSG:4326 GeoJSON via DuckDB."""
    if not shp_path.is_file():
        raise FileNotFoundError(f"Shapefile not found at {shp_path}")

    output_geojson_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("INSTALL spatial;")
        conn.execute("LOAD spatial;")
        shp_sql = shp_path.as_posix()
        rows = conn.execute(
            f"""
            SELECT
                CAST(LocationID AS INTEGER) AS zone_id,
                CAST(zone AS VARCHAR) AS zone,
                CAST(borough AS VARCHAR) AS borough,
                ST_AsGeoJSON(
                    ST_Transform(geom, 'EPSG:2263', 'EPSG:4326', always_xy := true)
                ) AS geom_json
            FROM ST_Read('{shp_sql}')
            WHERE LocationID IS NOT NULL
            ORDER BY zone_id;
            """
        ).fetchall()
    finally:
        conn.close()

    features: list[dict[str, Any]] = []
    for zone_id, zone_name, borough, geom_json in rows:
        if not geom_json:
            continue
        features.append(
            {
                "type": "Feature",
                "id": int(zone_id),
                "properties": {
                    "LocationID": int(zone_id),
                    "zone_id": int(zone_id),
                    "zone": str(zone_name or "Unknown"),
                    "borough": str(borough or "Unknown"),
                },
                "geometry": json.loads(geom_json),
            }
        )

    feature_collection = {"type": "FeatureCollection", "features": features}
    output_geojson_path.write_text(
        json.dumps(feature_collection) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "[DONE] Converted %s -> %s (%d zone polygons)",
        shp_path.name,
        output_geojson_path,
        len(features),
    )
    return output_geojson_path


def download_and_convert_taxi_zones(
    cfg: IngestionSettings = settings,
    force: bool = False,
) -> Path:
    """Download taxi_zones.zip, extract shapefile, and write WGS84 GeoJSON."""
    geo_dir = cfg.reference_raw_dir / "taxi_zones"
    geo_dir.mkdir(parents=True, exist_ok=True)
    zip_path = geo_dir / "taxi_zones.zip"
    output_geojson = cfg.processed_dir / DEFAULT_GEOJSON_FILENAME

    if not force and output_geojson.is_file() and output_geojson.stat().st_size > 0:
        logger.info("[SKIP] %s already exists.", output_geojson)
        return output_geojson

    if force or not zip_path.is_file() or zip_path.stat().st_size == 0:
        logger.info("[GET ] Downloading %s -> %s", TLC_TAXI_ZONES_ZIP_URL, zip_path)
        timeout = httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0)
        headers = {"User-Agent": "TransitIQ-DataIngestion/0.2"}
        with httpx.Client(timeout=timeout, headers=headers) as client:
            stream_download_with_retry(client, TLC_TAXI_ZONES_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(geo_dir)

    shp_candidates = list(geo_dir.rglob("*.shp"))
    if not shp_candidates:
        raise FileNotFoundError(f"No .shp file found after extracting {zip_path}")

    return convert_shapefile_to_wgs84_geojson(
        shp_path=shp_candidates[0],
        output_geojson_path=output_geojson,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NYC TLC taxi zone shapefile and convert to WGS84 GeoJSON."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-convert even if GeoJSON already exists.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    download_and_convert_taxi_zones(force=args.force)


if __name__ == "__main__":
    main()
