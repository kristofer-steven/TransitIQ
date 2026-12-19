"""Unit and API tests for V3 Urban Mobility Anomaly Detection (Week 13 / Milestone 13)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.memory.conversation_store import SQLiteConversationStore
from backend.observability.trace_store import SQLiteTraceStore
from frontend.charts import build_anomaly_figure
from ml.anomaly_detection.detectors import (
    ForecastResidualDetector,
    IsolationForestDetector,
    STLRobustZScoreDetector,
)
from ml.anomaly_detection.evaluate import (
    evaluate_detector,
    inject_synthetic_anomalies,
    run_anomaly_evaluation,
)
from ml.anomaly_detection.schemas import load_events_calendar, match_event_context
from ml.forecasting.features import generate_synthetic_zone_hourly_panel


def test_events_calendar_loader_and_matching() -> None:
    events = load_events_calendar()
    assert len(events) >= 15

    flood_ctx = match_event_context(date(2023, 9, 29), events=events)
    assert flood_ctx is not None
    assert "Flash Flood" in flood_ctx

    # Multi-day span (UNGA 2024: Sept 22 - Sept 30)
    unga_ctx = match_event_context(date(2024, 9, 25), events=events)
    assert unga_ctx is not None
    assert "UN General Assembly" in unga_ctx

    christmas_ctx = match_event_context(datetime(2024, 12, 25, 14, 0), events=events)
    assert christmas_ctx is not None
    assert "Christmas" in christmas_ctx

    normal_ctx = match_event_context(date(2024, 3, 14), events=events)
    assert normal_ctx is None


def test_all_three_detectors_detect_injected_zone_anomalies() -> None:
    end_dt = datetime(2024, 12, 31, 23, 0)
    start_dt = end_dt - timedelta(days=49) + timedelta(hours=1)
    eval_start = end_dt - timedelta(days=7) + timedelta(hours=1)

    panel = generate_synthetic_zone_hourly_panel(
        zone_ids=[132, 161],
        num_days=49,
        start_ts=start_dt,
        seed=7,
    )
    corrupted, gt, injections = inject_synthetic_anomalies(
        panel,
        eval_start=eval_start,
        seed=7,
    )
    assert len(injections) >= 4
    assert len(gt) >= 10

    detectors = [
        ForecastResidualDetector(z_threshold=3.0, min_deviation_pct=0.30),
        STLRobustZScoreDetector(z_threshold=3.5, min_deviation_pct=0.30),
        IsolationForestDetector(contamination=0.04, min_deviation_pct=0.30, random_state=7),
    ]

    metrics_by_name = {}
    for det in detectors:
        summary = det.detect(corrupted, level="zone", eval_start=eval_start)
        assert summary.level == "zone"
        assert summary.total_points_evaluated > 0
        assert summary.anomalies_detected > 0
        m = evaluate_detector(summary, gt, total_zone_weeks=2.0)
        metrics_by_name[det.method_name] = m

    # Primary forecast residual detector should achieve strong recall and F1
    assert metrics_by_name["forecast_residual"].recall >= 0.75
    assert metrics_by_name["forecast_residual"].f1 >= 0.60
    assert metrics_by_name["stl_robust_zscore"].recall >= 0.60
    assert metrics_by_name["isolation_forest"].true_positives >= 1


def test_borough_daily_granularity_detection() -> None:
    start_dt = datetime(2024, 11, 1, 0, 0)
    panel = generate_synthetic_zone_hourly_panel(
        zone_ids=[132, 161, 181],
        num_days=35,
        start_ts=start_dt,
        seed=11,
    )
    # Inject a dramatic -75% drop across Queens (zone 132) on 2024-12-03
    target_day = date(2024, 12, 3)
    mutated = panel.with_columns(
        pl.when(
            (pl.col("zone_id") == 132) & (pl.col("hour_ts").dt.date() == target_day)
        )
        .then(pl.col("pickups") * 0.25)
        .otherwise(pl.col("pickups"))
        .alias("pickups")
    )

    det = ForecastResidualDetector(z_threshold=3.0, min_deviation_pct=0.25)
    summary = det.detect(mutated, level="borough")
    assert summary.level == "borough"
    queens_hits = [
        a
        for a in summary.anomalies
        if a.entity_id == "Queens" and a.timestamp.date() == target_day
    ]
    assert len(queens_hits) == 1
    assert queens_hits[0].direction == "drop"
    assert queens_hits[0].deviation_pct < -0.5


def test_synthetic_injection_evaluation_writes_reports(tmp_path: Path) -> None:
    report = run_anomaly_evaluation(
        output_dir=tmp_path,
        zone_ids=[132, 161],
        total_days=42,
        eval_days=7,
        seed=42,
    )
    assert (tmp_path / "v3_anomaly_report.json").is_file()
    assert (tmp_path / "V3_ANOMALY_REPORT.md").is_file()
    assert len(report["detectors"]) == 3
    assert report["injected_points"] > 0
    assert report["best_f1"] > 0.0


def test_get_anomalies_api_endpoint(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "empty_missing.duckdb",
        trace_store=SQLiteTraceStore(tmp_path / "traces.sqlite"),
        conversation_store=SQLiteConversationStore(tmp_path / "conv.sqlite"),
    )
    client = TestClient(app)

    # Zone level without date filter
    resp_zone = client.get("/api/v1/anomalies", params={"level": "zone", "limit": 10})
    assert resp_zone.status_code == 200
    body_zone = resp_zone.json()
    assert body_zone["level"] == "zone"
    assert body_zone["method"] == "forecast_residual"
    assert body_zone["total_points_evaluated"] > 0
    assert isinstance(body_zone["anomalies"], list)

    # Borough level with explicit date
    resp_borough = client.get(
        "/api/v1/anomalies",
        params={"date": "2024-12-30", "level": "borough", "method": "stl_robust_zscore"},
    )
    assert resp_borough.status_code == 200
    body_b = resp_borough.json()
    assert body_b["level"] == "borough"
    assert body_b["date"] == "2024-12-30"
    assert body_b["method"] == "stl_robust_zscore"

    # Invalid date returns 422
    resp_bad = client.get("/api/v1/anomalies", params={"date": "not-a-date"})
    assert resp_bad.status_code == 422


def test_build_anomaly_figure() -> None:
    assert build_anomaly_figure([]) is None

    sample = [
        {
            "entity_id": "138",
            "entity_name": "Zone 138",
            "timestamp": "2024-12-25T19:00:00",
            "actual": 850.0,
            "expected": 340.0,
            "deviation_pct": 1.5,
            "z_score": 8.2,
            "severity": "critical",
            "possible_event_context": "Christmas Day 2024 (holiday)",
        },
        {
            "entity_id": "138",
            "entity_name": "Zone 138",
            "timestamp": "2024-12-30T15:00:00",
            "actual": 62.0,
            "expected": 256.0,
            "deviation_pct": -0.7578,
            "z_score": -6.1,
            "severity": "critical",
            "possible_event_context": "Year-End Holiday Week Travel Surge (major_event)",
        },
    ]
    fig = build_anomaly_figure(sample, level="zone", method="forecast_residual")
    assert fig is not None
    assert len(fig.data) == 2
