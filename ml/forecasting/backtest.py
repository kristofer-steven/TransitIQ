"""Rolling-origin backtesting and evaluation report for Demand Forecasting (§13.1 & §22.2 PRD)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from evaluation.runner import EXPERIMENTS_DIR
from ml.forecasting.features import (
    TARGET_COLUMN,
    generate_synthetic_zone_hourly_panel,
    load_zone_hourly_panel_from_duckdb,
)
from ml.forecasting.models import (
    DEFAULT_MODEL_PATH,
    DemandForecaster,
    SeasonalNaiveForecaster,
)

logger = logging.getLogger(__name__)


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mape_min_actual: float = 10.0,
) -> dict[str, float]:
    """Compute MAE, RMSE, and MAPE (excluding low-volume hours actual < 10 per §13.1 PRD)."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)

    errors = actual - pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    mask = actual >= mape_min_actual
    if np.any(mask):
        mape = float(np.mean(np.abs(errors[mask]) / actual[mask]) * 100.0)
    else:
        mape = 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "n_points": int(len(actual)),
    }


def run_rolling_origin_backtest(
    panel_df: pl.DataFrame,
    horizon_hours: int = 24,
    step_days: int = 7,
    min_train_days: int = 14,
) -> dict[str, Any]:
    """Evaluate Seasonal Naive vs. DemandForecaster via rolling-origin backtesting."""
    valid_df = panel_df.filter(pl.col("lag_168h").is_not_null()).sort("hour_ts")
    if valid_df.height < 48:
        raise ValueError("Insufficient hourly observations with 168h lag for rolling backtest.")

    min_ts: datetime = valid_df["hour_ts"].min()  # type: ignore[assignment]
    max_ts: datetime = valid_df["hour_ts"].max()  # type: ignore[assignment]

    first_origin = min_ts + timedelta(days=min_train_days)
    origins: list[datetime] = []
    cursor = first_origin
    while cursor + timedelta(hours=horizon_hours) <= max_ts:
        origins.append(cursor)
        cursor += timedelta(days=step_days)

    if not origins:
        # Fallback single 80/20 temporal split when span is short
        total_hours = int((max_ts - min_ts).total_seconds() // 3600)
        origins = [min_ts + timedelta(hours=max(int(total_hours * 0.8), 24))]

    all_actuals: list[np.ndarray] = []
    naive_preds: list[np.ndarray] = []
    gbr_preds: list[np.ndarray] = []
    gbr_model_name = "LightGBM"
    last_fitted_model: DemandForecaster | None = None

    for origin in origins:
        horizon_end = origin + timedelta(hours=horizon_hours)
        train_slice = valid_df.filter(pl.col("hour_ts") < origin)
        eval_slice = valid_df.filter(
            (pl.col("hour_ts") >= origin) & (pl.col("hour_ts") < horizon_end)
        )
        if train_slice.height < 24 or eval_slice.height == 0:
            continue

        naive = SeasonalNaiveForecaster().fit(train_slice)
        gbr = DemandForecaster().fit(train_slice)
        gbr_model_name = gbr.model_name
        last_fitted_model = gbr

        all_actuals.append(eval_slice[TARGET_COLUMN].to_numpy().astype(np.float64))
        naive_preds.append(naive.predict(eval_slice))
        gbr_preds.append(gbr.predict(eval_slice))

    if not all_actuals:
        raise RuntimeError("No valid rolling-origin folds produced evaluation rows.")

    y_true = np.concatenate(all_actuals)
    y_naive = np.concatenate(naive_preds)
    y_gbr = np.concatenate(gbr_preds)

    naive_metrics = compute_forecast_metrics(y_true, y_naive)
    gbr_metrics = compute_forecast_metrics(y_true, y_gbr)

    mae_improvement_pct = (
        ((naive_metrics["mae"] - gbr_metrics["mae"]) / naive_metrics["mae"]) * 100.0
        if naive_metrics["mae"] > 0
        else 0.0
    )

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "horizon_hours": horizon_hours,
        "rolling_origins_evaluated": len(all_actuals),
        "baseline_model": SeasonalNaiveForecaster.model_name,
        "challenger_model": gbr_model_name,
        "baseline_metrics": naive_metrics,
        "challenger_metrics": gbr_metrics,
        "mae_improvement_pct": round(mae_improvement_pct, 2),
        "meets_v2_target_15pct": mae_improvement_pct >= 15.0,
        "fitted_model": last_fitted_model,
    }


def render_forecast_report_markdown(report: dict[str, Any]) -> str:
    """Format forecasting backtest metrics into a Markdown report."""
    b = report["baseline_metrics"]
    c = report["challenger_metrics"]
    lines = [
        "# TransitIQ V2 — Hourly Zone Demand Forecasting Backtest Report",
        "",
        f"**Generated At (UTC):** `{report['generated_at_utc']}`  ",
        f"**Forecast Horizon:** `{report['horizon_hours']} hours`  ",
        f"**Rolling Origins Evaluated:** `{report['rolling_origins_evaluated']}`  ",
        f"**MAE Improvement vs. Seasonal Naive:** **{report['mae_improvement_pct']:.2f}%** "
        f"(V2 Target >= 15%: `{report['meets_v2_target_15pct']}`)",
        "",
        "## Model Comparison (§13.1 PRD)",
        "",
        "| Model | MAE | RMSE | MAPE (actual >= 10) | Eval Points |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| {report['baseline_model']} | {b['mae']:.4f} | {b['rmse']:.4f} | "
        f"{b['mape_pct']:.2f}% | {b['n_points']:,} |",
        f"| **{report['challenger_model']}** | **{c['mae']:.4f}** | **{c['rmse']:.4f}** | "
        f"**{c['mape_pct']:.2f}%** | {c['n_points']:,} |",
        "",
        "> **Limitation (§13.1 PRD):** Weather features use observed Central Park daily weather "
        "as a perfect-forecast proxy.",
        "",
    ]
    return "\n".join(lines)


def run_forecast_backtest_pipeline(
    use_synthetic: bool = False,
    output_dir: Path = EXPERIMENTS_DIR,
    save_model_path: Path | None = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Load hourly panel (or synthetic fallback), run rolling backtest, and persist report."""
    panel_df = pl.DataFrame()
    if not use_synthetic:
        try:
            panel_df = load_zone_hourly_panel_from_duckdb(top_n_zones=10)
        except Exception as exc:
            logger.warning("Could not load DuckDB hourly panel (%s); using synthetic panel.", exc)

    if panel_df.height < 24 * 21:
        logger.info("Using 42-day multi-zone synthetic panel for rolling-origin backtesting.")
        panel_df = generate_synthetic_zone_hourly_panel(num_days=42)

    result = run_rolling_origin_backtest(panel_df)
    fitted_model = result.pop("fitted_model", None)

    if save_model_path is not None and isinstance(fitted_model, DemandForecaster):
        fitted_model.save(save_model_path)
        logger.info("[DONE] Saved fitted DemandForecaster -> %s", save_model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "v2_forecasting_report.json"
    md_path = output_dir / "V2_FORECASTING_REPORT.md"

    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_forecast_report_markdown(result), encoding="utf-8")

    logger.info(
        "[DONE] Forecasting backtest: %s MAE=%.2f vs Naive MAE=%.2f (improvement=%.2f%%) -> %s",
        result["challenger_model"],
        result["challenger_metrics"]["mae"],
        result["baseline_metrics"]["mae"],
        result["mae_improvement_pct"],
        md_path,
    )
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Run V2 Demand Forecasting backtesting.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic multi-zone panel for fast offline backtesting.",
    )
    args = parser.parse_args()
    run_forecast_backtest_pipeline(use_synthetic=args.synthetic)


if __name__ == "__main__":
    main()
