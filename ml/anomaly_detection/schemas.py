"""Pydantic schemas and curated NYC event calendar loader for anomaly detection (§6 F-010)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

DEFAULT_EVENTS_PATH = Path(__file__).resolve().parents[2] / "data" / "schemas" / "events.yaml"


class CalendarEvent(BaseModel):
    """A verified NYC holiday, severe weather day, or major city event."""

    date: date
    end_date: date | None = None
    name: str
    category: Literal["holiday", "severe_weather", "major_event", "civic_event"]
    expected_direction: Literal["drop", "spike", "mixed"] = "mixed"
    description: str = ""

    def matches_date(self, target: date) -> bool:
        """Return True if target falls on or within this event's date span."""
        end = self.end_date or self.date
        return self.date <= target <= end


class AnomalyEvent(BaseModel):
    """Single detected mobility anomaly at (zone, hour) or (borough, day) granularity."""

    level: Literal["zone", "borough"]
    entity_id: str = Field(description="Zone ID (as string) or borough name")
    entity_name: str = Field(description="Human-readable zone or borough label")
    timestamp: datetime = Field(description="Hour timestamp (zone) or midnight date (borough)")
    actual: float
    expected: float
    deviation_pct: float = Field(description="Percentage deviation: (actual - expected) / expected")
    z_score: float = Field(description="Robust z-score or normalized anomaly score")
    severity: Literal["low", "medium", "high", "critical"]
    direction: Literal["drop", "spike"]
    method: str = Field(description="Detector identifier")
    possible_event_context: str | None = None


class DetectorMetrics(BaseModel):
    """Quantitative evaluation metrics on the synthetic anomaly injection benchmark (§13.2)."""

    method: str
    precision: float
    recall: float
    f1: float
    false_positive_rate_per_zone_week: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_injected_points: int
    total_zone_weeks: float


class AnomalyDetectionSummary(BaseModel):
    """Summary payload for anomaly detection runs and API responses."""

    level: Literal["zone", "borough"]
    method: str
    total_points_evaluated: int
    anomalies_detected: int
    anomalies: list[AnomalyEvent] = Field(default_factory=list)


def load_events_calendar(path: Path | None = None) -> list[CalendarEvent]:
    """Load the curated NYC 2023-2024 event calendar from YAML."""
    target = path or DEFAULT_EVENTS_PATH
    if not target.exists():
        return []
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    items = raw.get("events", [])
    return [CalendarEvent.model_validate(item) for item in items]


def match_event_context(
    target_date: date | datetime,
    events: list[CalendarEvent] | None = None,
) -> str | None:
    """Return a concise event context string if target_date matches any curated NYC event."""
    d = target_date.date() if isinstance(target_date, datetime) else target_date
    calendar = events if events is not None else load_events_calendar()
    matched = [ev for ev in calendar if ev.matches_date(d)]
    if not matched:
        return None
    return "; ".join(f"{ev.name} ({ev.category})" for ev in matched)


def classify_severity(
    abs_z: float,
    abs_dev_pct: float,
) -> Literal["low", "medium", "high", "critical"]:
    """Map robust z-score and relative deviation magnitude to a severity tier."""
    if abs_z >= 6.0 or abs_dev_pct >= 0.70:
        return "critical"
    if abs_z >= 4.5 or abs_dev_pct >= 0.50:
        return "high"
    if abs_z >= 3.5 or abs_dev_pct >= 0.35:
        return "medium"
    return "low"
