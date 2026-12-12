"""End-to-end FastAPI integration, explainer, chart selector, and trace store tests (§18.3)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.api.rate_limit import SlidingWindowRateLimiter
from backend.observability.trace_store import SQLiteTraceStore
from data.preprocessing.build_duckdb import build_star_schema
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.explanation.explainer import generate_grounded_explanation
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline
from text_to_sql.visualization.chart_selector import select_visualization


def test_automatic_visualization_selector() -> None:
    """Verify chart selector maps KPI, time trend, category comparison, and distribution shapes."""
    # 1. Single KPI -> metric
    viz_metric = select_visualization(["total_trips"], [(2923449,)], question="Total trips")
    assert viz_metric is not None and viz_metric.type == "metric"
    assert viz_metric.metric_value == 2923449

    # 2. Time trend -> line
    viz_line = select_visualization(
        ["pickup_date", "trip_count"],
        [(date(2024, 1, 1), 100), (date(2024, 1, 2), 140)],
        question="Daily trips",
    )
    assert viz_line is not None and viz_line.type == "line"
    assert viz_line.x == "pickup_date" and viz_line.y == "trip_count"

    # 3. Category comparison -> bar
    viz_bar = select_visualization(
        ["borough", "trip_count"],
        [("Manhattan", 152382), ("Brooklyn", 94122), ("Queens", 81441)],
        question="Trips by borough",
    )
    assert viz_bar is not None and viz_bar.type == "bar"
    assert viz_bar.x == "borough" and viz_bar.y == "trip_count"

    # 4. Distribution -> histogram
    viz_hist = select_visualization(
        ["trip_distance_mi"],
        [(1.2,), (2.4,), (3.1,), (5.5,), (8.0,)],
        question="Distance distribution",
    )
    assert viz_hist is not None and viz_hist.type == "histogram"
    assert viz_hist.x == "trip_distance_mi"


def test_grounded_result_explainer() -> None:
    """Verify explainer cites exact returned values, assumptions, and handles empty results."""
    kpi_text = generate_grounded_explanation(
        question="How many trips?",
        columns=["trip_count"],
        rows=[(152382,)],
        assumptions=["taxi = yellow and green combined"],
    )
    assert "152,382" in kpi_text
    assert "taxi = yellow and green combined" in kpi_text

    bar_text = generate_grounded_explanation(
        question="Trips by borough",
        columns=["borough", "trip_count"],
        rows=[("Manhattan", 152382), ("Brooklyn", 94122)],
    )
    assert "Manhattan" in bar_text
    assert "152,382" in bar_text
    assert "Brooklyn" in bar_text

    empty_text = generate_grounded_explanation(
        question="Trips in empty filter",
        columns=["zone", "trip_count"],
        rows=[],
    )
    assert "no matching records" in empty_text.lower()


def test_fastapi_query_health_traces_and_rate_limit(tmp_path: Path) -> None:
    """Test /api/v1/health, /api/v1/query, /api/v1/traces, SQLite logging, and 429 rate limit."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    mock_adapter = MockLLMAdapter(
        responses={
            "trips by zone": GeneratedSQLPayload(
                status="ok",
                sql=(
                    "SELECT z.zone, COUNT(*) AS trip_count "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "GROUP BY z.zone "
                    "ORDER BY trip_count DESC"
                ),
                referenced_tables=["fact_trips", "dim_zone"],
                assumptions=["demand = COUNT(*) of trips by pickup"],
            )
        }
    )

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=mock_adapter,
        experiment_mode="D",
        db_path=cfg.duckdb_path,
    )
    trace_store = SQLiteTraceStore(db_path=tmp_path / "traces.sqlite")
    rate_limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60.0)

    app = create_app(
        pipeline=pipeline,
        trace_store=trace_store,
        rate_limiter=rate_limiter,
        db_path=cfg.duckdb_path,
    )
    client = TestClient(app)

    # 1. Health endpoint
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["duckdb_connected"] is True
    assert health_data["fact_trips_count"] == 2

    # 2. Valid analytical query
    q_resp = client.post("/api/v1/query", json={"question": "Show trips by zone"})
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["status"] == "ok"
    assert q_data["row_count"] == 2
    assert q_data["visualization"]["type"] == "bar"
    assert q_data["visualization"]["x"] == "zone"
    assert q_data["visualization"]["y"] == "trip_count"
    assert len(q_data["explanation"]) > 10
    assert "demand = COUNT(*) of trips by pickup" in q_data["assumptions"]

    # 3. Refused query (handled by QueryGuard)
    ref_resp = client.post("/api/v1/query", json={"question": "How many trips occurred in 2019?"})
    assert ref_resp.status_code == 200
    ref_data = ref_resp.json()
    assert ref_data["status"] == "refused"
    assert "2019" in ref_data["refusal_reason"]

    # 4. Clarification needed query
    clar_resp = client.post("/api/v1/query", json={"question": "Which taxi zones are the best?"})
    assert clar_resp.status_code == 200
    assert clar_resp.json()["status"] == "clarification_needed"

    # 5. 4th request exceeds max_requests=3 -> HTTP 429
    rl_resp = client.post("/api/v1/query", json={"question": "Show trips by zone"})
    assert rl_resp.status_code == 429

    # 6. Verify all 3 completed requests were persisted in SQLite trace store & exposed via /traces
    traces_resp = client.get("/api/v1/traces?limit=10")
    assert traces_resp.status_code == 200
    traces_data = traces_resp.json()
    assert traces_data["count"] == 3
    statuses = {t["status"] for t in traces_data["traces"]}
    assert statuses == {"ok", "refused", "clarification_needed"}
