"""Plotly chart builder mapping VisualizationSpec to interactive figures (§6 F-007 & F-008)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

DEFAULT_ZONES_GEOJSON_PATH = Path("data/processed/nyc_taxi_zones.geojson")


def _column_values(columns: list[str], rows: list[list[Any]], col_name: str | None) -> list[Any]:
    """Extract a single column's values from row-major tabular data."""
    if not col_name or col_name not in columns:
        return []
    idx = columns.index(col_name)
    return [row[idx] for row in rows if idx < len(row)]


def build_plotly_figure(
    visualization: dict[str, Any] | None,
    columns: list[str],
    rows: list[list[Any]],
    geojson_path: Path | None = None,
) -> go.Figure | None:
    """Build a Plotly Figure for 'line', 'bar', 'histogram', 'scatter', or 'choropleth' specs."""
    if not visualization or not columns or not rows:
        return None

    viz_type = visualization.get("type")
    title = str(visualization.get("title") or "")
    x_col = visualization.get("x")
    y_col = visualization.get("y")

    if viz_type == "line":
        x_vals = _column_values(columns, rows, x_col)
        y_vals = _column_values(columns, rows, y_col)
        if not x_vals or not y_vals:
            return None
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    line={"width": 2.5, "color": "#2563EB"},
                    marker={"size": 6},
                )
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title=str(x_col).replace("_", " ").title(),
            yaxis_title=str(y_col).replace("_", " ").title(),
            template="plotly_white",
            height=420,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        return fig

    if viz_type == "bar":
        x_vals = _column_values(columns, rows, x_col)
        y_vals = _column_values(columns, rows, y_col)
        if not x_vals or not y_vals:
            return None
        fig = go.Figure(
            data=[
                go.Bar(
                    x=x_vals,
                    y=y_vals,
                    marker_color="#0EA5E9",
                )
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title=str(x_col).replace("_", " ").title(),
            yaxis_title=str(y_col).replace("_", " ").title(),
            template="plotly_white",
            height=420,
            margin={"l": 40, "r": 20, "t": 50, "b": 60},
        )
        return fig

    if viz_type == "histogram":
        x_vals = _column_values(columns, rows, x_col)
        if not x_vals:
            return None
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=x_vals,
                    marker_color="#10B981",
                )
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title=str(x_col).replace("_", " ").title(),
            yaxis_title="Count",
            template="plotly_white",
            height=420,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        return fig

    if viz_type == "scatter":
        x_vals = _column_values(columns, rows, x_col)
        y_vals = _column_values(columns, rows, y_col)
        if not x_vals or not y_vals:
            return None
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    marker={"size": 8, "color": "#8B5CF6", "opacity": 0.75},
                )
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title=str(x_col).replace("_", " ").title(),
            yaxis_title=str(y_col).replace("_", " ").title(),
            template="plotly_white",
            height=420,
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        return fig

    if viz_type == "choropleth":
        loc_vals = _column_values(columns, rows, x_col)
        z_vals = _column_values(columns, rows, y_col)
        if not loc_vals or not z_vals:
            return None

        target_geojson = geojson_path or DEFAULT_ZONES_GEOJSON_PATH
        if target_geojson.is_file():
            geojson_data = json.loads(target_geojson.read_text(encoding="utf-8"))
            is_id_key = str(x_col).lower() in {
                "zone_id",
                "pickup_zone_id",
                "dropoff_zone_id",
                "location_id",
                "locationid",
            }
            feature_key = "properties.LocationID" if is_id_key else "properties.zone"
            hover_names = (
                _column_values(columns, rows, "zone")
                if "zone" in columns
                else [str(v) for v in loc_vals]
            )
            fig = go.Figure(
                data=[
                    go.Choropleth(
                        geojson=geojson_data,
                        locations=loc_vals,
                        z=z_vals,
                        featureidkey=feature_key,
                        text=hover_names,
                        colorscale="YlOrRd",
                        colorbar_title=str(y_col).replace("_", " ").title(),
                        marker_line_width=0.5,
                        marker_line_color="#334155",
                    )
                ]
            )
            fig.update_geos(fitbounds="locations", visible=False)
            fig.update_layout(
                title=title,
                template="plotly_white",
                height=520,
                margin={"l": 10, "r": 10, "t": 50, "b": 10},
            )
            return fig

        # Graceful fallback if shapefile GeoJSON has not been downloaded yet
        fig = go.Figure(
            data=[
                go.Bar(
                    x=[str(v) for v in loc_vals[:25]],
                    y=z_vals[:25],
                    marker_color="#F59E0B",
                )
            ]
        )
        fig.update_layout(
            title=f"{title} (run 'make download-geo' for polygon map)",
            xaxis_title=str(x_col).replace("_", " ").title(),
            yaxis_title=str(y_col).replace("_", " ").title(),
            template="plotly_white",
            height=420,
            margin={"l": 40, "r": 20, "t": 50, "b": 60},
        )
        return fig

    return None


def build_forecast_figure(
    predictions: list[dict[str, Any]],
    zone_id: int,
    model_name: str = "LightGBM",
) -> go.Figure | None:
    """Build an interactive Plotly line chart for hourly zone demand predictions (F-009)."""
    if not predictions:
        return None
    x_vals = [p["hour_ts"] for p in predictions]
    y_vals = [p["predicted_trips"] for p in predictions]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=f"Forecast ({model_name})",
                line={"width": 2.5, "color": "#EA580C", "dash": "solid"},
                marker={"size": 6},
            )
        ]
    )
    fig.update_layout(
        title=f"Hourly Demand Forecast — Zone {zone_id} ({model_name})",
        xaxis_title="Hour (NYC Local Time)",
        yaxis_title="Predicted Pickups",
        template="plotly_white",
        height=400,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return fig
