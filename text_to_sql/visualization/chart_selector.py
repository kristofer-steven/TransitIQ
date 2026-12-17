"""Automatic visualization selection based on result shape and column types (§6 F-007 PRD)."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from backend.api.schemas import VisualizationSpec

TIME_COLUMN_KEYWORDS: tuple[str, ...] = (
    "date",
    "day",
    "hour",
    "hr",
    "month",
    "year",
    "week",
    "ts",
    "time",
    "timestamp",
)

GEO_ZONE_ID_COLUMNS: frozenset[str] = frozenset(
    {"zone_id", "pickup_zone_id", "dropoff_zone_id", "location_id", "locationid"}
)
GEO_ZONE_NAME_COLUMNS: frozenset[str] = frozenset(
    {"zone", "pickup_zone", "dropoff_zone"}
)
MAP_QUESTION_KEYWORDS: tuple[str, ...] = (
    "map",
    "choropleth",
    "geographic",
    "geospatial",
    "by zone",
    "across zones",
    "spatial",
)


def _is_numeric(val: Any) -> bool:
    return isinstance(val, (int, float, Decimal)) and not isinstance(val, bool)


def _is_temporal(col_name: str, sample_val: Any) -> bool:
    if isinstance(sample_val, (date, datetime)):
        return True
    lower = col_name.lower()
    return any(
        lower == kw or lower.endswith(f"_{kw}") or lower.startswith(f"{kw}_")
        for kw in TIME_COLUMN_KEYWORDS
    )


def select_visualization(
    columns: list[str],
    rows: list[tuple[Any, ...]] | list[list[Any]],
    question: str = "",
) -> VisualizationSpec | None:
    """Choose the most suitable MVP chart type (metric, line, bar, histogram, or table)."""
    if not columns or not rows:
        return None

    num_rows = len(rows)
    num_cols = len(columns)
    first_row = rows[0]

    # 1. Single KPI -> Metric Card (1 row, 1 numeric value or 1 label + 1 numeric value)
    if num_rows == 1:
        if num_cols == 1:
            return VisualizationSpec(
                type="metric",
                title=question.strip() or columns[0].replace("_", " ").title(),
                metric_label=columns[0].replace("_", " ").title(),
                metric_value=first_row[0],
            )
        if num_cols == 2 and _is_numeric(first_row[1]) and not _is_numeric(first_row[0]):
            return VisualizationSpec(
                type="metric",
                title=question.strip() or f"{columns[1]} ({first_row[0]})",
                metric_label=f"{first_row[0]} — {columns[1].replace('_', ' ').title()}",
                metric_value=first_row[1],
            )
        return VisualizationSpec(type="table", title=question.strip())

    # Identify column roles from first non-null sample per column
    samples: list[Any] = []
    for col_idx in range(num_cols):
        sample = None
        for r in rows[:20]:
            if r[col_idx] is not None:
                sample = r[col_idx]
                break
        samples.append(sample)

    numeric_cols = [
        columns[i] for i in range(num_cols) if _is_numeric(samples[i])
    ]
    temporal_cols = [
        columns[i] for i in range(num_cols) if _is_temporal(columns[i], samples[i])
    ]
    categorical_cols = [
        columns[i]
        for i in range(num_cols)
        if columns[i] not in numeric_cols and columns[i] not in temporal_cols
    ]

    # 2. Distribution -> Histogram (single numeric column with multiple rows)
    if num_cols == 1 and len(numeric_cols) == 1 and num_rows >= 5:
        return VisualizationSpec(
            type="histogram",
            x=numeric_cols[0],
            title=question.strip() or f"Distribution of {numeric_cols[0]}",
        )

    # 3. Geographic zone demand -> Choropleth Map (V2 F-007/F-008)
    lower_cols = [c.lower() for c in columns]
    zone_id_col = next(
        (columns[i] for i, lc in enumerate(lower_cols) if lc in GEO_ZONE_ID_COLUMNS),
        None,
    )
    zone_name_col = next(
        (columns[i] for i, lc in enumerate(lower_cols) if lc in GEO_ZONE_NAME_COLUMNS),
        None,
    )
    metric_for_map = next(
        (c for c in numeric_cols if c.lower() not in GEO_ZONE_ID_COLUMNS),
        None,
    )
    lower_q = question.lower()
    is_map_query = any(kw in lower_q for kw in MAP_QUESTION_KEYWORDS)
    if metric_for_map and num_rows >= 3 and (zone_id_col or (zone_name_col and is_map_query)):
        geo_x = zone_id_col or zone_name_col
        return VisualizationSpec(
            type="choropleth",
            x=geo_x,
            y=metric_for_map,
            title=question.strip() or f"{metric_for_map} by NYC Taxi Zone",
        )

    # 4. Time trend -> Line Chart (temporal x-axis + numeric y-axis)
    if temporal_cols and numeric_cols:
        x_col = temporal_cols[0]
        y_candidates = [c for c in numeric_cols if c != x_col]
        if y_candidates:
            y_col = y_candidates[0]
            return VisualizationSpec(
                type="line",
                x=x_col,
                y=y_col,
                title=question.strip() or f"{y_col} over {x_col}",
            )

    # 5. Correlation -> Scatter Plot (2+ numeric columns, no categorical/temporal x-axis, V2 F-007)
    if not categorical_cols and not temporal_cols and len(numeric_cols) >= 2 and num_rows >= 3:
        return VisualizationSpec(
            type="scatter",
            x=numeric_cols[0],
            y=numeric_cols[1],
            title=question.strip() or f"{numeric_cols[1]} vs {numeric_cols[0]}",
        )

    # 6. Category comparison -> Bar Chart (categorical x-axis + numeric y-axis)
    if categorical_cols and numeric_cols:
        x_col = categorical_cols[0]
        y_col = numeric_cols[0]
        return VisualizationSpec(
            type="bar",
            x=x_col,
            y=y_col,
            title=question.strip() or f"{y_col} by {x_col}",
        )

    return VisualizationSpec(type="table", title=question.strip())
