"""Unit tests for Week 11 Zone-Level Geospatial Analytics & Interactive Choropleth Maps (F-008)."""

from __future__ import annotations

import json
from pathlib import Path

from data.preprocessing.build_spatial import compute_zone_geo_dataframe_from_geojson
from frontend.charts import build_plotly_figure
from text_to_sql.visualization.chart_selector import select_visualization


def _write_mini_nyc_geojson(path: Path) -> Path:
    """Write a synthetic 3-zone GeoJSON where zones 161 and 162 share a boundary edge."""
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": 161,
                "properties": {
                    "LocationID": 161,
                    "zone_id": 161,
                    "zone": "Midtown Center",
                    "borough": "Manhattan",
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-73.980, 40.750],
                            [-73.970, 40.750],
                            [-73.970, 40.760],
                            [-73.980, 40.760],
                            [-73.980, 40.750],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "id": 162,
                "properties": {
                    "LocationID": 162,
                    "zone_id": 162,
                    "zone": "Midtown East",
                    "borough": "Manhattan",
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-73.970, 40.750],
                            [-73.960, 40.750],
                            [-73.960, 40.760],
                            [-73.970, 40.760],
                            [-73.970, 40.750],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "id": 132,
                "properties": {
                    "LocationID": 132,
                    "zone_id": 132,
                    "zone": "JFK Airport",
                    "borough": "Queens",
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-73.800, 40.630],
                            [-73.770, 40.630],
                            [-73.770, 40.655],
                            [-73.800, 40.655],
                            [-73.800, 40.630],
                        ]
                    ],
                },
            },
        ],
    }
    path.write_text(json.dumps(fc), encoding="utf-8")
    return path


def test_zone_geo_centroids_area_and_adjacency(tmp_path: Path) -> None:
    """Verify polygon centroid, positive area_sq_mi, and touching zone adjacency detection."""
    geojson_path = _write_mini_nyc_geojson(tmp_path / "mini_zones.geojson")
    df = compute_zone_geo_dataframe_from_geojson(geojson_path)
    assert df.height == 3

    z161 = df.filter(df["zone_id"] == 161).row(0, named=True)
    z162 = df.filter(df["zone_id"] == 162).row(0, named=True)
    z132 = df.filter(df["zone_id"] == 132).row(0, named=True)

    assert 40.75 <= z161["centroid_lat"] <= 40.76
    assert -73.98 <= z161["centroid_lon"] <= -73.97
    assert z161["area_sq_mi"] > 0.0

    # Zones 161 and 162 share the edge at lon=-73.970, while JFK (132) is isolated
    assert "162" in z161["adjacent_zone_ids"]
    assert "161" in z162["adjacent_zone_ids"]
    assert z132["adjacent_zone_ids"] == ""


def test_chart_selector_detects_choropleth_and_scatter() -> None:
    """Verify V2 chart selector routes zone demand to choropleth and 2-numeric to scatter."""
    viz_map = select_visualization(
        columns=["zone_id", "zone", "pickups"],
        rows=[
            (161, "Midtown Center", 14200),
            (162, "Midtown East", 11800),
            (132, "JFK Airport", 9500),
        ],
        question="Show pickup demand by zone during Friday evening",
    )
    assert viz_map is not None
    assert viz_map.type == "choropleth"
    assert viz_map.x == "zone_id"
    assert viz_map.y == "pickups"

    viz_scatter = select_visualization(
        columns=["trip_distance_mi", "fare_amount"],
        rows=[(1.5, 10.0), (5.2, 24.5), (12.0, 52.0), (18.4, 70.0)],
        question="Correlation between trip distance and base fare",
    )
    assert viz_scatter is not None
    assert viz_scatter.type == "scatter"
    assert viz_scatter.x == "trip_distance_mi"
    assert viz_scatter.y == "fare_amount"


def test_plotly_choropleth_and_scatter_figures(tmp_path: Path) -> None:
    """Verify Plotly builds both Choropleth (with GeoJSON) and Scatter figures cleanly."""
    geojson_path = _write_mini_nyc_geojson(tmp_path / "mini_zones.geojson")

    choropleth_fig = build_plotly_figure(
        visualization={
            "type": "choropleth",
            "x": "zone_id",
            "y": "pickups",
            "title": "Friday Evening Demand",
        },
        columns=["zone_id", "zone", "pickups"],
        rows=[
            [161, "Midtown Center", 14200],
            [162, "Midtown East", 11800],
            [132, "JFK Airport", 9500],
        ],
        geojson_path=geojson_path,
    )
    assert choropleth_fig is not None
    assert choropleth_fig.data[0].type == "choropleth"

    scatter_fig = build_plotly_figure(
        visualization={
            "type": "scatter",
            "x": "trip_distance_mi",
            "y": "fare_amount",
            "title": "Fare vs Distance",
        },
        columns=["trip_distance_mi", "fare_amount"],
        rows=[[1.5, 10.0], [5.2, 24.5], [12.0, 52.0]],
    )
    assert scatter_fig is not None
    assert scatter_fig.data[0].type == "scatter"
