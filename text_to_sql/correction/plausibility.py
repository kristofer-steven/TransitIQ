"""Empty-result and semantic plausibility checks for V2 Advanced Self-Correction (F-005)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

# Canonical string values in dimension tables whose case mismatches cause silent empty results
CANONICAL_LITERAL_VALUES: dict[str, str] = {
    "manhattan": "Manhattan",
    "brooklyn": "Brooklyn",
    "queens": "Queens",
    "bronx": "Bronx",
    "staten island": "Staten Island",
    "ewr": "EWR",
    "jfk airport": "JFK Airport",
    "laguardia airport": "LaGuardia Airport",
    "newark airport": "Newark Airport",
    "midtown center": "Midtown Center",
    "yellow zone": "Yellow Zone",
    "boro zone": "Boro Zone",
    "airports": "Airports",
    "credit card": "Credit card",
    "cash": "Cash",
    "standard rate": "Standard rate",
    "negotiated fare": "Negotiated fare",
}

QUOTED_LITERAL_RE = re.compile(r"'([^']{2,40})'")
NON_NEGATIVE_METRIC_HINTS: tuple[str, ...] = (
    "distance",
    "duration",
    "fare",
    "revenue",
    "total_amount",
    "tip",
    "toll",
    "count",
    "trips",
    "pickups",
    "dropoffs",
    "speed",
    "mph",
)


@dataclass(frozen=True)
class PlausibilityCheckResult:
    """Outcome of checking executed SQL results for semantic / empty-result anomalies."""

    is_plausible: bool
    warnings: list[str] = field(default_factory=list)
    feedback_message: str = ""


def _is_numeric(val: Any) -> bool:
    return isinstance(val, (int, float, Decimal)) and not isinstance(val, bool)


def _find_case_mismatch_literals(sql: str) -> list[tuple[str, str]]:
    """Find string literals in `sql` that match a known dimension value only case-insensitively."""
    mismatches: list[tuple[str, str]] = []
    for match in QUOTED_LITERAL_RE.finditer(sql):
        literal = match.group(1)
        canonical = CANONICAL_LITERAL_VALUES.get(literal.lower())
        if canonical is not None and literal != canonical:
            mismatches.append((literal, canonical))
    return mismatches


def check_result_plausibility(
    sql: str,
    columns: list[str],
    rows: list[tuple[Any, ...]],
) -> PlausibilityCheckResult:
    """Inspect query results for empty-set casing bugs or implausible negative metrics."""
    warnings: list[str] = []
    case_mismatches = _find_case_mismatch_literals(sql)

    # 1. Empty result set (0 rows)
    if len(rows) == 0:
        if case_mismatches:
            fixes = ", ".join(f"'{bad}' -> '{good}'" for bad, good in case_mismatches)
            warnings.append(
                f"Query returned 0 rows and contains case-mismatched string literal(s): {fixes}."
            )
        else:
            warnings.append(
                "Query returned 0 rows. Verify JOIN conditions, string filter casing "
                "(e.g., 'Manhattan', 'Credit card'), and date/hour predicates."
            )

    # 2. Single-row COUNT(*) = 0 or NULL aggregate caused by case-mismatched literal
    elif len(rows) == 1 and case_mismatches:
        first_row = rows[0]
        all_zero_or_null = all(
            (v is None) or (_is_numeric(v) and float(v) == 0.0)
            for v in first_row
        )
        if all_zero_or_null:
            fixes = ", ".join(f"'{bad}' -> '{good}'" for bad, good in case_mismatches)
            warnings.append(
                "Query returned 0 / NULL aggregate with case-mismatched string literal(s): "
                f"{fixes}."
            )

    # 3. Implausible negative values in strictly non-negative metrics (clean fact_trips)
    if rows and columns and "trips_quarantine" not in sql.lower():
        for col_idx, col_name in enumerate(columns):
            lower_col = col_name.lower()
            if any(hint in lower_col for hint in NON_NEGATIVE_METRIC_HINTS):
                neg_vals = [
                    float(r[col_idx])
                    for r in rows[:50]
                    if col_idx < len(r) and _is_numeric(r[col_idx]) and float(r[col_idx]) < 0.0
                ]
                if neg_vals:
                    warnings.append(
                        f"Column '{col_name}' contains unexpected negative value(s) "
                        f"(min={min(neg_vals):.2f}) on clean analytical data."
                    )

    if warnings:
        return PlausibilityCheckResult(
            is_plausible=False,
            warnings=warnings,
            feedback_message="Result Plausibility Warning: " + " ".join(warnings),
        )

    return PlausibilityCheckResult(is_plausible=True)
