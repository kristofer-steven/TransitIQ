"""Result-set comparison rules (EX) and Text-to-SQL evaluation metrics (§11.2 & §12 PRD)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

import sqlglot

FLOAT_REL_TOL = 1e-4
FLOAT_ABS_TOL = 1e-6

FailureCategory = Literal[
    "none",
    "wrong_status",
    "hallucinated_object",
    "syntax_or_validation_error",
    "wrong_join",
    "wrong_time_range",
    "wrong_aggregation",
    "wrong_column",
    "wrong_filter",
]


def _normalize_cell(val: Any) -> Any:
    """Normalize a single database cell value for hashing and tolerance-aware comparison."""
    if val is None:
        return None
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, (int, float, Decimal)) and not isinstance(val, bool):
        fval = float(val)
        if math.isnan(fval):
            return ("float_nan", 0)
        if math.isinf(fval):
            return ("float_inf", 1 if fval > 0 else -1)
        return ("num", fval)
    if isinstance(val, datetime):
        return ("dt", val.isoformat())
    if isinstance(val, date):
        return ("date", val.isoformat())
    return ("str", str(val).strip())


def cells_equal(
    gold_val: Any,
    cand_val: Any,
    rel_tol: float = FLOAT_REL_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> bool:
    """Compare two cell values with 1e-4 relative tolerance for numbers (§11.2 PRD)."""
    g = _normalize_cell(gold_val)
    c = _normalize_cell(cand_val)
    if g is None or c is None:
        return g is None and c is None

    if g[0] == "num" and c[0] == "num":
        return math.isclose(g[1], c[1], rel_tol=rel_tol, abs_tol=abs_tol)

    return g == c


def rows_equal(
    gold_row: tuple[Any, ...],
    cand_row: tuple[Any, ...],
    rel_tol: float = FLOAT_REL_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> bool:
    """Compare two projected rows positionally after projecting candidate to gold column count."""
    if len(cand_row) < len(gold_row):
        return False
    projected_cand = cand_row[: len(gold_row)]
    return all(
        cells_equal(g_cell, c_cell, rel_tol=rel_tol, abs_tol=abs_tol)
        for g_cell, c_cell in zip(gold_row, projected_cand, strict=True)
    )


def _quantize_row_for_bucket(row: tuple[Any, ...], col_count: int) -> tuple[Any, ...]:
    """Create a coarse hashable bucket key so multiset matching stays fast on large result sets."""
    key_parts: list[Any] = []
    for cell in row[:col_count]:
        norm = _normalize_cell(cell)
        if norm is None:
            key_parts.append(None)
        elif norm[0] == "num":
            val = norm[1]
            if abs(val) < 1e-6:
                key_parts.append(("num", 0))
            else:
                # Coarse order-of-magnitude bucket
                exponent = int(math.floor(math.log10(abs(val))))
                mantissa = round(val / (10**exponent), 2)
                key_parts.append(("num", exponent, mantissa))
        else:
            key_parts.append(norm)
    return tuple(key_parts)


def _numeric_rank_order_matches(
    gold_rows: list[tuple[Any, ...]],
    cand_rows: list[tuple[Any, ...]],
    rel_tol: float = FLOAT_REL_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> bool:
    """Check whether numeric cells at every row position match in order (for tie resolution)."""
    if not gold_rows or len(gold_rows) != len(cand_rows):
        return False
    col_count = len(gold_rows[0])
    for g_row, c_row in zip(gold_rows, cand_rows, strict=True):
        for col_idx in range(col_count):
            g_norm = _normalize_cell(g_row[col_idx])
            c_norm = _normalize_cell(c_row[col_idx])
            if (g_norm and g_norm[0] == "num") or (c_norm and c_norm[0] == "num"):
                if not cells_equal(
                    g_row[col_idx],
                    c_row[col_idx],
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                ):
                    return False
    return True


def compare_result_sets(
    gold_rows: list[tuple[Any, ...]],
    cand_rows: list[tuple[Any, ...]],
    order_matters: bool = False,
    rel_tol: float = FLOAT_REL_TOL,
    abs_tol: float = FLOAT_ABS_TOL,
) -> bool:
    """Compare candidate SQL result rows against gold SQL result rows (§11.2 PRD).

    - Projects candidate rows to gold column count (ignores extra trailing columns/names).
    - For top-N / LIMIT queries where candidate returns more rows than gold, compares top-N if
      `order_matters` is True.
    - When `order_matters` is True, compares row-by-row in order (with tie handling via multiset
      when numeric rank values at each position are identical).
    - When `order_matters` is False, compares as a multiset of rows using tolerance-aware matching.
    """
    if not gold_rows and not cand_rows:
        return True
    if not gold_rows or not cand_rows:
        return False

    gold_col_count = len(gold_rows[0])
    if any(len(r) < gold_col_count for r in cand_rows):
        return False

    if order_matters:
        # Top-N comparison: if candidate did not clamp to gold's top-N, compare top len(gold_rows)
        if len(cand_rows) < len(gold_rows):
            return False
        sliced_cand = cand_rows[: len(gold_rows)]
        strict_order_ok = all(
            rows_equal(g_row, c_row, rel_tol=rel_tol, abs_tol=abs_tol)
            for g_row, c_row in zip(gold_rows, sliced_cand, strict=True)
        )
        if strict_order_ok:
            return True
        # PRD §11.2: "ties handled by set comparison" — if numeric rank values match at every
        # position (a tie), check multiset equality on the top-N slice.
        if _numeric_rank_order_matches(
            gold_rows, sliced_cand, rel_tol=rel_tol, abs_tol=abs_tol
        ):
            return compare_result_sets(
                gold_rows=gold_rows,
                cand_rows=sliced_cand,
                order_matters=False,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
        return False

    if len(gold_rows) != len(cand_rows):
        return False

    # Group candidate rows by coarse bucket for fast O(N) average multiset matching
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for idx, c_row in enumerate(cand_rows):
        b_key = _quantize_row_for_bucket(c_row, gold_col_count)
        buckets.setdefault(b_key, []).append(idx)

    used_cand_indices: set[int] = set()

    for g_row in gold_rows:
        g_key = _quantize_row_for_bucket(g_row, gold_col_count)
        matched_idx: int | None = None

        # First search in the same coarse bucket
        for cand_idx in buckets.get(g_key, []):
            if cand_idx not in used_cand_indices and rows_equal(
                g_row, cand_rows[cand_idx], rel_tol=rel_tol, abs_tol=abs_tol
            ):
                matched_idx = cand_idx
                break

        # Fallback linear scan if float boundary straddled two coarse buckets
        if matched_idx is None:
            for cand_idx, c_row in enumerate(cand_rows):
                if cand_idx not in used_cand_indices and rows_equal(
                    g_row, c_row, rel_tol=rel_tol, abs_tol=abs_tol
                ):
                    matched_idx = cand_idx
                    break

        if matched_idx is None:
            return False
        used_cand_indices.add(matched_idx)

    return len(used_cand_indices) == len(gold_rows)


def normalize_sql_for_exact_match(sql: str | None) -> str:
    """Transpile SQL to canonical lowercase DuckDB syntax without trailing LIMIT 1000."""
    if not sql or not sql.strip():
        return ""
    try:
        parsed = sqlglot.parse_one(sql, read="duckdb")
        return parsed.sql(dialect="duckdb", normalize=True).strip().lower()
    except Exception:
        return " ".join(sql.strip().lower().split())


@dataclass(frozen=True)
class SchemaLinkingMetrics:
    """Table and column recall/precision for a single question (§11.2 PRD)."""

    table_recall: float
    table_precision: float
    column_recall: float


def compute_schema_linking_metrics(
    expected_tables: list[str],
    expected_columns: list[str],
    retrieved_tables: list[str],
    retrieved_columns: list[str] | None = None,
) -> SchemaLinkingMetrics:
    """Compute schema-linking recall and precision against expected benchmark tables/columns."""
    exp_tbls = {t.lower() for t in expected_tables}
    ret_tbls = {t.lower() for t in retrieved_tables}

    if not exp_tbls:
        tbl_recall = 1.0
        tbl_precision = 1.0 if not ret_tbls else 1.0
    else:
        hits = len(exp_tbls & ret_tbls)
        tbl_recall = hits / len(exp_tbls)
        tbl_precision = (hits / len(ret_tbls)) if ret_tbls else 0.0

    exp_cols = {c.lower() for c in expected_columns}
    if not exp_cols:
        col_recall = 1.0
    elif retrieved_columns is not None:
        ret_cols = {c.lower() for c in retrieved_columns}
        col_recall = len(exp_cols & ret_cols) / len(exp_cols)
    else:
        # If full tables are retrieved, any column belonging to a retrieved table is present
        covered_cols = {
            c for c in exp_cols if c.split(".", 1)[0] in ret_tbls
        }
        col_recall = len(covered_cols) / len(exp_cols)

    return SchemaLinkingMetrics(
        table_recall=round(tbl_recall, 4),
        table_precision=round(tbl_precision, 4),
        column_recall=round(col_recall, 4),
    )


def categorize_failure(
    expected_status: str,
    actual_status: str,
    is_ex_match: bool,
    validation_errors: list[str],
    expected_tables: list[str],
    actual_tables: list[str],
    expected_columns: list[str],
    actual_columns: list[str],
    gold_row_count: int,
    actual_row_count: int,
    tags: list[str] | None = None,
) -> FailureCategory:
    """Classify an evaluation failure into one of the PRD §12 failure categories."""
    if expected_status == "ok" and validation_errors:
        joined_err = " ".join(validation_errors).lower()
        if "does not exist" in joined_err or "not in the allowlisted" in joined_err:
            return "hallucinated_object"
        return "syntax_or_validation_error"

    if expected_status != actual_status:
        if expected_status == "ok" and actual_status == "error":
            return "syntax_or_validation_error"
        return "wrong_status"

    if expected_status != "ok":
        return "none"

    if is_ex_match:
        return "none"

    exp_tbl_set = {t.lower() for t in expected_tables}
    act_tbl_set = {t.lower() for t in actual_tables}
    if exp_tbl_set != act_tbl_set:
        return "wrong_join"

    exp_col_set = {c.lower() for c in expected_columns}
    act_col_set = {c.lower() for c in actual_columns}
    if not exp_col_set.issubset(act_col_set):
        if tags and "time" in tags:
            return "wrong_time_range"
        return "wrong_column"

    if tags and "time" in tags:
        return "wrong_time_range"

    if gold_row_count != actual_row_count:
        return "wrong_aggregation"

    return "wrong_filter"


def summarize_failure_categories(categories: list[FailureCategory]) -> dict[str, int]:
    """Count occurrences of each failure category (excluding 'none')."""
    counts = Counter(c for c in categories if c != "none")
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
