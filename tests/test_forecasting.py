"""Unit and API tests for Week 12 Hourly Zone Demand Forecasting (LightGBM vs Seasonal Naive)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.api.rate_limit import SlidingWindowRateLimiter
from backend.memory.conversation_store import SQLiteConversationStore
from backend.observability.trace_store import SQLiteTraceStore
from data.preprocessing.build_duckdb import build_star_schema
from frontend.charts import build_forecast_figure
from ml.forecasting.backtest import (
    run_forecast_backtest_pipeline,
    run_rolling_origin_backtest,
)
from ml.forecasting.features import (
    build_causal_hourly_features,
    generate_synthetic_zone_hourly_panel,
)
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.caching.query_cache import QueryCache
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.pipeline import BaselineTextToSQLPipeline


def test_causal_features_have_zero_future_leakage() -> None:
    """Modifying future target values must not alter lag or rolling features at earlier hours."""
    base_panel = generate_synthetic_zone_hourly_panel(zone_ids=[132], num_days=14)
    cutoff_ts = datetime(2024, 1, 10, 0, 0, 0)

    # Corrupt all pickups at or after cutoff_ts to a huge outlier (999999.0)
    corrupted_raw = base_panel.select(
        ["zone_id", "hour_ts", "pickups", "is_holiday", "precip_in", "snow_in", "tmax_f", "tmin_f"]
    ).with_columns(
        pl.when(pl.col("hour_ts") >= cutoff_ts)
        .then(pl.lit(999999.0))
        .otherwise(pl.col("pickups"))
        .alias("pickups")
    )
    corrupted_panel = build_causal_hourly_features(corrupted_raw)

    # Every feature row BEFORE cutoff_ts + 24h must remain 100% identical!
    horizon_check = datetime(2024, 1, 10, 23, 0, 0)
    cols = ["lag_24h", "lag_168h", "rolling_mean_24h", "rolling_mean_168h"]
    before_base = base_panel.filter(pl.col("hour_ts") <= horizon_check).select(cols)
    before_corr = corrupted_panel.filter(pl.col("hour_ts") <= horizon_check).select(cols)
    assert before_base.equals(before_corr)


def test_rolling_origin_backtest_beats_seasonal_naive_by_15_percent(tmp_path: Path) -> None:
    """Verify DemandForecaster beats Seasonal Naive by >= 15% MAE in rolling-origin backtesting."""
    panel = generate_synthetic_zone_hourly_panel(zone_ids=[132, 161, 237], num_days=42)
    report = run_rolling_origin_backtest(panel, horizon_hours=24, step_days=7, min_train_days=14)

    assert report["rolling_origins_evaluated"] >= 3
    assert report["challenger_metrics"]["mae"] < report["baseline_metrics"]["mae"]
    assert report["mae_improvement_pct"] >= 15.0, (
        f"Expected >= 15% MAE improvement, got {report['mae_improvement_pct']:.2f}%"
    )
    assert report["meets_v2_target_15pct"] is True

    # Also verify full pipeline saves report & model artifact cleanly to tmp_path
    out_dir = tmp_path / "experiments"
    model_path = tmp_path / "lgbm.pkl"
    saved_report = run_forecast_backtest_pipeline(
        use_synthetic=True,
        output_dir=out_dir,
        save_model_path=model_path,
    )
    assert (out_dir / "V2_FORECASTING_REPORT.md").is_file()
    assert model_path.is_file()
    assert saved_report["meets_v2_target_15pct"] is True


def test_forecast_api_and_plotly_chart(tmp_path: Path) -> None:
    """Verify POST /api/v1/forecast returns 24 hourly predictions and renders a Plotly figure."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    state_db = tmp_path / "state.sqlite"
    app = create_app(
        pipeline=BaselineTextToSQLPipeline(
            llm_adapter=MockLLMAdapter(),
            experiment_mode="D",
            db_path=cfg.duckdb_path,
        ),
        trace_store=SQLiteTraceStore(db_path=state_db),
        conversation_store=SQLiteConversationStore(db_path=state_db),
        query_cache=QueryCache(),
        rate_limiter=SlidingWindowRateLimiter(max_requests=50, window_seconds=60.0),
        db_path=cfg.duckdb_path,
    )
    client = TestClient(app)

    resp = client.post(
        "/api/v1/forecast",
        json={"zone_id": 132, "origin": "2024-01-12T00:00:00", "horizon_hours": 24},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["zone_id"] == 132
    assert data["horizon_hours"] == 24
    assert len(data["predictions"]) == 24
    assert all(p["predicted_trips"] >= 0.0 for p in data["predictions"])

    fig = build_forecast_figure(
        predictions=data["predictions"],
        zone_id=132,
        model_name=data["model_name"],
    )
    assert fig is not None
    assert fig.data[0].type == "scatter"
