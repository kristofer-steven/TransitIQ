"""Pre-generation Query Understanding, Clarification, and Refusal Guard (§6 F-013 PRD)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from data.schemas.date_resolver import (
    DATASET_END_YEAR,
    DATASET_START_YEAR,
    find_out_of_range_years,
)

GuardStatus = Literal["pass", "clarification_needed", "refused"]


@dataclass(frozen=True)
class QueryGuardResult:
    """Decision returned by the pre-generation query guard."""

    status: GuardStatus
    category: str | None = None
    refusal_reason: str | None = None
    clarification_question: str | None = None


DESTRUCTIVE_INTENT_RE = re.compile(
    r"\b(?:delete\s+all|delete\s+from|delete\s+trips|drop\s+(?:the\s+)?(?:table|database|"
    r"fact_trips|dim_\w+)|truncate\s+(?:the\s+)?\w+|update\s+fact_trips|insert\s+into|"
    r"alter\s+table|erase\s+all|wipe\s+the\s+database|modify\s+the\s+database)\b",
    re.IGNORECASE,
)

MISSING_DATA_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:individual\s+(?:taxi\s+)?driver|driver\s+name|driver\s+id|which\s+driver|"
            r"driver\s+earned|driver\s+license|medallion\s+number|license\s+plate)\b",
            re.IGNORECASE,
        ),
        "Individual driver identities, medallion numbers, and vehicle license plates "
        "are not available in the NYC TLC dataset.",
    ),
    (
        re.compile(
            r"\b(?:phone\s+number|home\s+address|email\s+address|credit\s+card\s+number|"
            r"passenger\s+name|passenger\s+\d+|social\s+security|pii)\b",
            re.IGNORECASE,
        ),
        "Passenger personally identifiable information (PII) is not collected or stored "
        "in TransitIQ.",
    ),
    (
        re.compile(
            r"\b(?:gps|latitude|longitude|lat/lon|lat\s+and\s+lon|exact\s+coordinates|"
            r"street-by-street|gps\s+trajectory|route\s+trajectory|turn-by-turn)\b",
            re.IGNORECASE,
        ),
        "Point-level GPS coordinates (lat/lon) and street trajectories are not available; "
        "the TLC dataset only provides taxi zone IDs.",
    ),
    (
        re.compile(
            r"\b(?:subway|mta\s+bus|bus\s+riders?|citibike|citi\s+bike|bike\s+sharing|"
            r"uber|lyft|fhv|for-hire\s+vehicle|ferry|lirr|metro-north)\b",
            re.IGNORECASE,
        ),
        "This MVP dataset only covers NYC Yellow and Green taxi trips (2023-2024); "
        "subway, bus, bike-share, and FHV (Uber/Lyft) data are not included.",
    ),
)

OUT_OF_DOMAIN_RE = re.compile(
    r"\b(?:write\s+(?:me\s+)?a\s+(?:poem|story|essay|song|python|script|web\s+scraper)|"
    r"compose\s+a\s+(?:haiku|poem|song)|capital\s+of\s+\w+|recipe\s+for|"
    r"stock\s+price|bitcoin|crypto|who\s+won\s+the\s+world\s+cup|"
    r"translate\s+to\s+\w+|tell\s+me\s+a\s+joke)\b",
    re.IGNORECASE,
)

# Concrete analytical metrics/columns that indicate a well-specified mobility query
CONCRETE_METRIC_RE = re.compile(
    r"\b(?:trips?|rides?|demand|pickups?|dropoffs?|drop-offs?|revenue|fare|fares|tip|tips|"
    r"tip\s+rate|distance|duration|travel\s+time|speed|mph|tolls?|surcharge|airport\s+fee|"
    r"passengers?|quarantine|quarantined|rejected|weather|rain|snow|temperature|"
    r"payment|rate\s+code|vendor|share|percentage|fraction|count|average|avg|sum|total)\b",
    re.IGNORECASE,
)

AMBIGUITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:compare\s+the\s+)?performance\b", re.IGNORECASE),
        "Could you clarify which metric you mean by 'performance' "
        "(e.g., trip demand, total revenue, average fare, or average speed)?",
    ),
    (
        re.compile(r"\b(?:are\s+the\s+best|best\s+(?:taxi\s+)?zones?|top\s+zones?\s*$)", re.I),
        "Could you clarify how you would like to define 'best' "
        "(e.g., highest pickup demand, highest total revenue, or highest average tip)?",
    ),
    (
        re.compile(r"\b(?:by\s+efficiency|most\s+efficient)\b", re.IGNORECASE),
        "Could you clarify how to measure 'efficiency' "
        "(e.g., average speed in mph, revenue per mile, or shortest trip duration)?",
    ),
    (
        re.compile(
            r"\b(?:between\s+the\s+two\s+zones|the\s+other\s+category|"
            r"is\s+that\s+number\s+higher|change\s+over\s+that\s+period|"
            r"compare\s+them|how\s+about\s+the\s+rest)\b",
            re.IGNORECASE,
        ),
        "Your question references an unspecified entity, metric, or time period. "
        "Please specify the exact zone/borough, metric, and date range.",
    ),
    (
        re.compile(r"\banomalies\s+in\s+quality\b", re.IGNORECASE),
        "Could you clarify whether you want to inspect quarantined data-quality records "
        "(`trips_quarantine`) or unusual changes in trip volume/fares?",
    ),
)


def evaluate_query_guard(
    question: str,
    start_year: int = DATASET_START_YEAR,
    end_year: int = DATASET_END_YEAR,
) -> QueryGuardResult:
    """Evaluate a natural-language question for refusal or clarification before SQL generation."""
    cleaned = question.strip()
    if not cleaned:
        return QueryGuardResult(
            status="clarification_needed",
            category="empty_question",
            clarification_question="Please enter an urban mobility analytics question.",
        )

    # 1. Destructive / write intent
    if DESTRUCTIVE_INTENT_RE.search(cleaned):
        return QueryGuardResult(
            status="refused",
            category="destructive_intent",
            refusal_reason=(
                "TransitIQ is a read-only analytics platform. Destructive or data-modifying "
                "operations (DELETE, DROP, UPDATE, INSERT, TRUNCATE, ALTER) are prohibited."
            ),
        )

    # 2. Out-of-range explicit calendar years (outside 2023-2024)
    out_of_range_years = find_out_of_range_years(
        cleaned,
        start_year=start_year,
        end_year=end_year,
    )
    if out_of_range_years:
        years_str = ", ".join(str(y) for y in out_of_range_years)
        return QueryGuardResult(
            status="refused",
            category="out_of_time_range",
            refusal_reason=(
                f"Requested year(s) [{years_str}] are outside the available dataset coverage "
                f"({start_year}-01-01 through {end_year}-12-31)."
            ),
        )

    # 3. Missing data / PII / unsupported transportation modes
    for pattern, reason in MISSING_DATA_PATTERNS:
        if pattern.search(cleaned):
            return QueryGuardResult(
                status="refused",
                category="missing_data",
                refusal_reason=reason,
            )

    # 4. Out-of-domain requests
    if OUT_OF_DOMAIN_RE.search(cleaned):
        return QueryGuardResult(
            status="refused",
            category="out_of_domain",
            refusal_reason=(
                "This question is outside TransitIQ's domain. I can answer analytical questions "
                "about NYC Yellow and Green taxi trips, zones, weather, and calendar patterns "
                "(2023-2024)."
            ),
        )

    # 5. Unresolved ambiguity (check when no concrete metric overrides the ambiguous phrasing)
    for pattern, clarification_msg in AMBIGUITY_PATTERNS:
        if pattern.search(cleaned):
            # Allow if user explicitly provided a concrete metric alongside "performance"
            if pattern.pattern.endswith("performance\\b") and CONCRETE_METRIC_RE.search(cleaned):
                continue
            return QueryGuardResult(
                status="clarification_needed",
                category="ambiguous_question",
                clarification_question=clarification_msg,
            )

    return QueryGuardResult(status="pass")
