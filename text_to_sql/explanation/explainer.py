"""Numerically grounded natural-language explanation generator (§6 F-006 PRD).

Every number cited in the explanation is taken directly from the returned rows
(or explicitly computed as a simple aggregate of returned rows). Empty result sets
are reported honestly without inventing values.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float, Decimal)) and not isinstance(val, bool)


def _format_value(val: Any, col_name: str = "") -> str:
    """Format a scalar cell value cleanly for human-readable prose."""
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d %H:%M")
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, (float, Decimal)):
        fval = float(val)
        lower_col = col_name.lower()
        if any(tok in lower_col for tok in ("fare", "revenue", "tip", "toll", "amount", "fee")):
            if "rate" in lower_col or "pct" in lower_col or "share" in lower_col:
                return f"{fval:.2f}"
            return f"${fval:,.2f}"
        if "pct" in lower_col or "percent" in lower_col:
            return f"{fval:.2f}%"
        if fval.is_integer():
            return f"{int(fval):,}"
        return f"{fval:,.2f}"
    return str(val)


def _humanize_column(col_name: str) -> str:
    """Convert snake_case SQL column names into readable labels."""
    return col_name.replace("_", " ").strip()


def generate_grounded_explanation(
    question: str,
    columns: list[str],
    rows: list[tuple[Any, ...]] | list[list[Any]],
    assumptions: list[str] | None = None,
    truncated: bool = False,
    status: str = "ok",
    clarification_question: str | None = None,
    refusal_reason: str | None = None,
    error: str | None = None,
) -> str:
    """Generate a concise, strictly data-grounded explanation for a TransitIQ query result."""
    if status == "clarification_needed":
        return clarification_question or "Please clarify your question with a specific metric."
    if status == "refused":
        return refusal_reason or "This request cannot be answered by TransitIQ."
    if status == "error":
        return f"Unable to complete the query: {error or 'unexpected error'}."

    assumption_suffix = ""
    if assumptions:
        joined = "; ".join(assumptions)
        assumption_suffix = f" Assumptions applied: {joined}."

    if not rows or not columns:
        return (
            "The query executed successfully but returned no matching records for the "
            f"specified filters.{assumption_suffix}"
        )

    num_rows = len(rows)
    num_cols = len(columns)

    # Case 1: Single-row KPI result (1 row, 1-3 columns)
    if num_rows == 1:
        first_row = rows[0]
        if num_cols == 1:
            col_label = _humanize_column(columns[0])
            val_str = _format_value(first_row[0], columns[0])
            return f"The {col_label} is {val_str}.{assumption_suffix}"

        parts = [
            f"{_humanize_column(col)}: {_format_value(val, col)}"
            for col, val in zip(columns, first_row, strict=True)
        ]
        return f"Result summary — {', '.join(parts)}.{assumption_suffix}"

    # Case 2: Multi-row tabular / ranked / time-series result
    # Identify the primary label column (first non-numeric column) and primary metric column
    label_idx: int | None = None
    metric_idx: int | None = None
    for idx in range(num_cols):
        sample_val = rows[0][idx]
        if label_idx is None and not _is_number(sample_val):
            label_idx = idx
        elif metric_idx is None and _is_number(sample_val):
            metric_idx = idx

    if label_idx is not None and metric_idx is not None:
        label_col = columns[label_idx]
        metric_col = columns[metric_idx]
        metric_label = _humanize_column(metric_col)

        # Find highest and lowest numeric entries among returned rows
        numeric_entries = [
            (r[label_idx], float(r[metric_idx]), r[metric_idx])
            for r in rows
            if _is_number(r[metric_idx])
        ]
        if numeric_entries:
            top_entry = max(numeric_entries, key=lambda item: item[1])
            top_label = _format_value(top_entry[0], label_col)
            top_val = _format_value(top_entry[2], metric_col)

            runner_up_text = ""
            if len(numeric_entries) >= 2:
                sorted_desc = sorted(numeric_entries, key=lambda item: item[1], reverse=True)
                second = sorted_desc[1]
                runner_up_text = (
                    f", followed by {_format_value(second[0], label_col)} "
                    f"({_format_value(second[2], metric_col)})"
                )

            trunc_note = " (results truncated at row limit)" if truncated else ""
            return (
                f"Returned {num_rows:,} rows{trunc_note}. "
                f"{top_label} recorded the highest {metric_label} at {top_val}{runner_up_text}."
                f"{assumption_suffix}"
            )

    trunc_note = " (truncated at row limit)" if truncated else ""
    first_preview = ", ".join(
        f"{_humanize_column(c)}={_format_value(v, c)}"
        for c, v in zip(columns[:3], rows[0][:3], strict=True)
    )
    return (
        f"Returned {num_rows:,} rows{trunc_note} across {num_cols} columns. "
        f"First row: {first_preview}.{assumption_suffix}"
    )
