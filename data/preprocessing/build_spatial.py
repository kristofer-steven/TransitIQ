"""Zone-level geospatial builder computing centroids, area, and zone adjacency (dim_zone_geo)."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from data.ingestion.config import IngestionSettings, settings
from data.ingestion.download_zones_geo import DEFAULT_GEOJSON_FILENAME

logger = logging.getLogger(__name__)

# Fallback borough reference coordinates (lat, lon) when GeoJSON shapefile is absent (e.g., CI)
BOROUGH_FALLBACK_COORDS: dict[str, tuple[float, float]] = {
    "Manhattan": (40.7831, -73.9712),
    "Brooklyn": (40.6782, -73.9442),
    "Queens": (40.7282, -73.7949),
    "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
    "EWR": (40.6895, -74.1745),
    "Unknown": (40.7128, -74.0060),
}


def _extract_exterior_rings(geometry: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Return exterior (lon, lat) rings from a GeoJSON Polygon or MultiPolygon."""
    gtype = geometry.get("type")
    coords = geometry.get("coordinates") or []
    rings: list[list[tuple[float, float]]] = []

    if gtype == "Polygon" and coords:
        ring = [(float(pt[0]), float(pt[1])) for pt in coords[0] if len(pt) >= 2]
        if len(ring) >= 3:
            rings.append(ring)
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly and poly[0]:
                ring = [(float(pt[0]), float(pt[1])) for pt in poly[0] if len(pt) >= 2]
                if len(ring) >= 3:
                    rings.append(ring)
    return rings


def _compute_ring_area_sq_mi_and_centroid(
    ring: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """Approximate polygon area in sq miles and centroid (lat, lon) using local equirectangular."""
    if not ring:
        return 0.0, 40.7128, -74.0060

    mean_lat = sum(pt[1] for pt in ring) / len(ring)
    mean_lon = sum(pt[0] for pt in ring) / len(ring)

    # Miles per degree at NYC latitude (~40.7 deg N)
    miles_per_deg_lat = 69.05
    miles_per_deg_lon = 69.17 * math.cos(math.radians(mean_lat))

    area2 = 0.0
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i][0] * miles_per_deg_lon, ring[i][1] * miles_per_deg_lat
        x2, y2 = (
            ring[(i + 1) % n][0] * miles_per_deg_lon,
            ring[(i + 1) % n][1] * miles_per_deg_lat,
        )
        area2 += (x1 * y2) - (x2 * y1)

    area_sq_mi = abs(area2) * 0.5
    return round(area_sq_mi, 4), round(mean_lat, 6), round(mean_lon, 6)


def compute_zone_geo_dataframe_from_geojson(geojson_path: Path) -> pl.DataFrame:
    """Parse WGS84 GeoJSON and compute zone centroids, areas, and touching zone adjacency."""
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    features = data.get("features") or []

    zone_meta: dict[int, dict[str, Any]] = {}
    zone_bboxes: dict[int, tuple[float, float, float, float]] = {}
    zone_vertex_sets: dict[int, set[tuple[int, int]]] = {}

    for feat in features:
        props = feat.get("properties") or {}
        raw_id = props.get("LocationID") or props.get("zone_id") or feat.get("id")
        if raw_id is None:
            continue
        zid = int(raw_id)
        geom = feat.get("geometry") or {}
        rings = _extract_exterior_rings(geom)
        if not rings:
            continue

        total_area = 0.0
        weighted_lat = 0.0
        weighted_lon = 0.0
        all_lons: list[float] = []
        all_lats: list[float] = []
        quantized_verts: set[tuple[int, int]] = set()

        for ring in rings:
            area, clat, clon = _compute_ring_area_sq_mi_and_centroid(ring)
            weight = max(area, 1e-6)
            total_area += area
            weighted_lat += clat * weight
            weighted_lon += clon * weight
            for lon, lat in ring:
                all_lons.append(lon)
                all_lats.append(lat)
                # Quantize to ~10m grid (1e-4 deg) for fast shared-boundary adjacency detection
                quantized_verts.add((round(lon * 10_000), round(lat * 10_000)))

        total_weight = max(total_area, 1e-6 * len(rings))
        zone_meta[zid] = {
            "zone_id": zid,
            "zone": str(props.get("zone") or "Unknown"),
            "borough": str(props.get("borough") or "Unknown"),
            "centroid_lat": round(weighted_lat / total_weight, 6),
            "centroid_lon": round(weighted_lon / total_weight, 6),
            "area_sq_mi": round(total_area, 4),
        }
        zone_bboxes[zid] = (min(all_lons), min(all_lats), max(all_lons), max(all_lats))
        zone_vertex_sets[zid] = quantized_verts

    # Detect adjacent zones via bounding-box intersection + shared quantized boundary vertices
    sorted_ids = sorted(zone_meta.keys())
    adjacency: dict[int, list[int]] = {zid: [] for zid in sorted_ids}
    pad = 0.0005

    for idx_a, zid_a in enumerate(sorted_ids):
        min_x1, min_y1, max_x1, max_y1 = zone_bboxes[zid_a]
        verts_a = zone_vertex_sets[zid_a]
        for zid_b in sorted_ids[idx_a + 1 :]:
            min_x2, min_y2, max_x2, max_y2 = zone_bboxes[zid_b]
            if (
                max_x1 + pad < min_x2
                or max_x2 + pad < min_x1
                or max_y1 + pad < min_y2
                or max_y2 + pad < min_y1
            ):
                continue
            if verts_a & zone_vertex_sets[zid_b]:
                adjacency[zid_a].append(zid_b)
                adjacency[zid_b].append(zid_a)

    rows = []
    for zid in sorted_ids:
        meta = zone_meta[zid]
        adj_str = ",".join(str(x) for x in sorted(adjacency[zid]))
        rows.append({**meta, "adjacent_zone_ids": adj_str})

    schema = {
        "zone_id": pl.Int32,
        "zone": pl.String,
        "borough": pl.String,
        "centroid_lat": pl.Float64,
        "centroid_lon": pl.Float64,
        "area_sq_mi": pl.Float64,
        "adjacent_zone_ids": pl.String,
    }
    return pl.DataFrame(rows, schema=schema).sort("zone_id")


def build_fallback_zone_geo_dataframe(dim_zone_df: pl.DataFrame) -> pl.DataFrame:
    """Create a schema-conformant dim_zone_geo table when shapefile GeoJSON is not downloaded."""
    rows = []
    for r in dim_zone_df.iter_rows(named=True):
        borough = str(r.get("borough") or "Unknown")
        lat, lon = BOROUGH_FALLBACK_COORDS.get(borough, (40.7128, -74.0060))
        rows.append(
            {
                "zone_id": int(r["zone_id"]),
                "zone": str(r["zone"]),
                "borough": borough,
                "centroid_lat": lat,
                "centroid_lon": lon,
                "area_sq_mi": 0.5,
                "adjacent_zone_ids": "",
            }
        )
    schema = {
        "zone_id": pl.Int32,
        "zone": pl.String,
        "borough": pl.String,
        "centroid_lat": pl.Float64,
        "centroid_lon": pl.Float64,
        "area_sq_mi": pl.Float64,
        "adjacent_zone_ids": pl.String,
    }
    return pl.DataFrame(rows, schema=schema).sort("zone_id")


def build_dim_zone_geo_in_duckdb(
    conn: duckdb.DuckDBPyConnection,
    cfg: IngestionSettings = settings,
    dim_zone_df: pl.DataFrame | None = None,
) -> int:
    """Populate `dim_zone_geo` inside an active writable DuckDB connection."""
    geojson_path = cfg.processed_dir / DEFAULT_GEOJSON_FILENAME
    if geojson_path.is_file() and geojson_path.stat().st_size > 0:
        geo_df = compute_zone_geo_dataframe_from_geojson(geojson_path)
    else:
        if dim_zone_df is None:
            z_rows = conn.execute("SELECT zone_id, zone, borough FROM dim_zone;").fetchall()
            dim_zone_df = pl.DataFrame(
                z_rows,
                schema={"zone_id": pl.Int32, "zone": pl.String, "borough": pl.String},
                orient="row",
            )
        geo_df = build_fallback_zone_geo_dataframe(dim_zone_df)

    conn.execute("DROP TABLE IF EXISTS dim_zone_geo;")
    conn.register("_dim_zone_geo_df", geo_df)
    conn.execute("CREATE TABLE dim_zone_geo AS SELECT * FROM _dim_zone_geo_df;")
    conn.unregister("_dim_zone_geo_df")
    return geo_df.height


def run_build_spatial(cfg: IngestionSettings = settings) -> int:
    """Standalone entrypoint to build or refresh `dim_zone_geo` in the existing DuckDB file."""
    if not cfg.duckdb_path.is_file():
        raise FileNotFoundError(f"DuckDB database not found at {cfg.duckdb_path}")

    conn = duckdb.connect(str(cfg.duckdb_path))
    try:
        count = build_dim_zone_geo_in_duckdb(conn, cfg=cfg)
    finally:
        conn.close()

    logger.info("[DONE] Built dim_zone_geo (%d zones) in %s", count, cfg.duckdb_path)
    return count


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Build dim_zone_geo spatial table in DuckDB.")
    parser.parse_args()
    run_build_spatial()


if __name__ == "__main__":
    main()
