"""Structured SQL error parser and targeted schema re-retriever for V2 Self-Correction (F-005)."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from data.schemas.loader import (
    ForeignKeyEntry,
    SchemaCatalog,
    TableCatalogEntry,
    load_catalog,
)

MISSING_COL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Column\s+'([^']+)'\s+does\s+not\s+exist", re.IGNORECASE),
    re.compile(r'Referenced\s+column\s+"([^"]+)"\s+not\s+found', re.IGNORECASE),
    re.compile(r'column\s+"([^"]+)"\s+does\s+not\s+exist', re.IGNORECASE),
    re.compile(r"Binder\s+Error:.*?'([^']+)'\s+not\s+found", re.IGNORECASE),
)

MISSING_TABLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Table\s+'([^']+)'\s+is\s+not\s+in\s+the\s+allowlisted", re.IGNORECASE),
    re.compile(r"Table\s+with\s+name\s+([a-zA-Z0-9_]+)\s+does\s+not\s+exist", re.IGNORECASE),
    re.compile(r"Unknown\s+table\s+or\s+alias\s+'([^']+)'", re.IGNORECASE),
)

COLUMN_SYNONYM_HINTS: dict[str, list[str]] = {
    "area": ["dim_zone.zone", "dim_zone.borough"],
    "pickup_area": ["dim_zone.zone", "fact_trips.pickup_zone_id"],
    "dropoff_area": ["dim_zone.zone", "fact_trips.dropoff_zone_id"],
    "location": ["dim_zone.zone", "fact_trips.pickup_zone_id"],
    "neighborhood": ["dim_zone.zone", "dim_zone.borough"],
    "borough_name": ["dim_zone.borough"],
    "zone_name": ["dim_zone.zone"],
    "trip_time": ["fact_trips.trip_duration_min"],
    "duration": ["fact_trips.trip_duration_min"],
    "travel_time": ["fact_trips.trip_duration_min"],
    "distance": ["fact_trips.trip_distance_mi"],
    "trip_distance": ["fact_trips.trip_distance_mi"],
    "fare": ["fact_trips.fare_amount"],
    "tip": ["fact_trips.tip_amount"],
    "revenue": ["fact_trips.total_amount"],
    "payment_method": ["dim_payment_type.payment_type", "fact_trips.payment_type_id"],
    "payment_type": ["dim_payment_type.payment_type", "fact_trips.payment_type_id"],
    "rain": ["weather_daily.precip_in"],
    "precipitation": ["weather_daily.precip_in"],
    "snow": ["weather_daily.snow_in"],
    "temperature": ["weather_daily.tmax_f", "weather_daily.tmin_f"],
}


@dataclass(frozen=True)
class TargetedReRetrievalResult:
    """Extracted error entities, candidate column/table hints, and expanded schema context."""

    missing_columns: list[str] = field(default_factory=list)
    missing_tables: list[str] = field(default_factory=list)
    suggested_hints: list[str] = field(default_factory=list)
    expanded_tables: list[TableCatalogEntry] = field(default_factory=list)
    expanded_joins: list[ForeignKeyEntry] = field(default_factory=list)


def extract_missing_entities(error_message: str) -> tuple[list[str], list[str]]:
    """Extract hallucinated column and table names from validator or DuckDB error text."""
    missing_cols: list[str] = []
    for pat in MISSING_COL_PATTERNS:
        for m in pat.finditer(error_message):
            val = m.group(1).strip()
            if val and val not in missing_cols:
                missing_cols.append(val)

    missing_tables: list[str] = []
    for pat in MISSING_TABLE_PATTERNS:
        for m in pat.finditer(error_message):
            val = m.group(1).strip()
            if val and val not in missing_tables:
                missing_tables.append(val)

    return missing_cols, missing_tables


def parse_error_and_suggest_context(
    error_message: str,
    current_tables: list[TableCatalogEntry],
    catalog: SchemaCatalog | None = None,
) -> TargetedReRetrievalResult:
    """Parse error feedback, suggest closest valid columns/tables, and expand schema context."""
    cat = catalog or load_catalog()
    missing_cols, missing_tables = extract_missing_entities(error_message)

    all_col_refs: dict[str, str] = {}
    for tbl in cat.tables:
        if not tbl.allow_query:
            continue
        for col in tbl.columns:
            all_col_refs[f"{tbl.name}.{col.name}"] = col.name

    seed_table_names: set[str] = {t.name for t in current_tables}
    hints: list[str] = []

    # 1. Suggest replacements for missing columns
    for bad_col in missing_cols:
        bad_lower = bad_col.lower().split(".")[-1]
        candidates: list[str] = []

        if bad_lower in COLUMN_SYNONYM_HINTS:
            candidates.extend(COLUMN_SYNONYM_HINTS[bad_lower])

        # Fuzzy match against all catalog column names
        col_names_only = list(set(all_col_refs.values()))
        fuzzy_col_matches = difflib.get_close_matches(bad_lower, col_names_only, n=3, cutoff=0.45)
        for fc in fuzzy_col_matches:
            for full_ref, col_only in all_col_refs.items():
                if col_only == fc and full_ref not in candidates:
                    candidates.append(full_ref)

        # Token overlap fallback (e.g., "pickup_area" shares "pickup" with pickup_zone_id)
        if not candidates:
            bad_tokens = set(bad_lower.split("_"))
            for full_ref, col_only in all_col_refs.items():
                if bad_tokens & set(col_only.lower().split("_")):
                    candidates.append(full_ref)
                    if len(candidates) >= 3:
                        break

        top_candidates = candidates[:3]
        for ref in top_candidates:
            tbl_part = ref.split(".", 1)[0]
            seed_table_names.add(tbl_part)

        if top_candidates:
            hints.append(
                f"Column '{bad_col}' does not exist; consider using: {', '.join(top_candidates)}."
            )

    # 2. Suggest replacements for missing tables
    allow_table_names = sorted(cat.allowlisted_table_names())
    for bad_tbl in missing_tables:
        fuzzy_tbls = difflib.get_close_matches(bad_tbl.lower(), allow_table_names, n=2, cutoff=0.4)
        for ft in fuzzy_tbls:
            seed_table_names.add(ft)
        if fuzzy_tbls:
            hints.append(
                f"Table '{bad_tbl}' is not allowlisted; closest valid table(s): "
                f"{', '.join(fuzzy_tbls)}."
            )

    expanded_names, expanded_joins = cat.find_connecting_tables_and_joins(seed_table_names)
    expanded_tables = [t for t in cat.tables if t.name in expanded_names]

    return TargetedReRetrievalResult(
        missing_columns=missing_cols,
        missing_tables=missing_tables,
        suggested_hints=hints,
        expanded_tables=expanded_tables,
        expanded_joins=expanded_joins,
    )
