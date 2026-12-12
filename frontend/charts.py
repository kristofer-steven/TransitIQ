"""Plotly chart builder mapping VisualizationSpec to interactive figures (§6 F-007 PRD)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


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
) -> go.Figure | None:
    """Build a Plotly Figure for 'line', 'bar', or 'histogram' specs; return None otherwise."""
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

    return None
