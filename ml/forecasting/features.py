"""Strictly causal hourly feature engineering for zone-level demand forecasting (§6 F-009)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from data.db import readonly_connection

FEATURE_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "precip_in",
    "snow_in",
    "tmax_f",
    "tmin_f",
    "lag_24h",
    "lag_168h",
    "rolling_mean_24h",
    "rolling_mean_168h",
)

TARGET_COLUMN = "pickups"


def build_causal_hourly_features(hourly_df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal calendar, lag (24h, 168h), and rolling mean features per zone.

    All rolling means are shifted by 24 hours (`shift(24)`) so that every feature at timestamp `t`
    depends strictly on observations at or before `t - 24h`, ensuring zero target leakage across
    a 24-hour multi-step forecast horizon.
    """
    required = {"zone_id", "hour_ts", "pickups"}
    missing = required - set(hourly_df.columns)
    if missing:
        raise ValueError(f"hourly_df is missing required columns: {sorted(missing)}")

    df = hourly_df.sort(["zone_id", "hour_ts"])

    # Fill optional calendar/weather columns if not already joined
    if "is_holiday" not in df.columns:
        df = df.with_columns(pl.lit(False).alias("is_holiday"))
    for w_col, default_val in (
        ("precip_in", 0.0),
        ("snow_in", 0.0),
        ("tmax_f", 55.0),
        ("tmin_f", 40.0),
    ):
        if w_col not in df.columns:
            df = df.with_columns(pl.lit(default_val, dtype=pl.Float64).alias(w_col))

    df = df.with_columns(
        pl.col("zone_id").cast(pl.Int32),
        pl.col("pickups").cast(pl.Float64),
        pl.col("hour_ts").dt.hour().cast(pl.Int32).alias("hour"),
        pl.col("hour_ts").dt.weekday().cast(pl.Int32).alias("day_of_week"),
        pl.col("hour_ts").dt.month().cast(pl.Int32).alias("month"),
        pl.col("hour_ts").dt.weekday().is_in([6, 7]).cast(pl.Int32).alias("is_weekend"),
        pl.col("is_holiday").fill_null(False).cast(pl.Int32).alias("is_holiday"),
        pl.col("precip_in").fill_null(0.0).cast(pl.Float64),
        pl.col("snow_in").fill_null(0.0).cast(pl.Float64),
        pl.col("tmax_f").fill_null(55.0).cast(pl.Float64),
        pl.col("tmin_f").fill_null(40.0).cast(pl.Float64),
    )

    # Strictly causal lags and rolling means (shifted by 24h so 24h horizon has zero leakage)
    df = df.with_columns(
        pl.col("pickups").shift(24).over("zone_id").alias("lag_24h"),
        pl.col("pickups").shift(168).over("zone_id").alias("lag_168h"),
        pl.col("pickups")
        .shift(24)
        .rolling_mean(window_size=24, min_samples=1)
        .over("zone_id")
        .alias("rolling_mean_24h"),
        pl.col("pickups")
        .shift(24)
        .rolling_mean(window_size=168, min_samples=1)
        .over("zone_id")
        .alias("rolling_mean_168h"),
    )

    return df


def load_zone_hourly_panel_from_duckdb(
    db_path: Path | None = None,
    zone_ids: list[int] | None = None,
    top_n_zones: int = 20,
) -> pl.DataFrame:
    """Load a gap-free hourly panel joined with dim_date and weather_daily from DuckDB."""
    with readonly_connection(db_path=db_path) as conn:
        if zone_ids:
            target_zones = [int(z) for z in zone_ids]
        else:
            top_rows = conn.execute(
                """
                SELECT zone_id
                FROM agg_zone_hourly_demand
                GROUP BY zone_id
                ORDER BY SUM(pickups) DESC
                LIMIT ?;
                """,
                [int(top_n_zones)],
            ).fetchall()
            target_zones = [int(r[0]) for r in top_rows]

        if not target_zones:
            return pl.DataFrame()

        bounds = conn.execute(
            "SELECT MIN(hour_ts), MAX(hour_ts) FROM agg_zone_hourly_demand;"
        ).fetchone()
        if not bounds or bounds[0] is None or bounds[1] is None:
            return pl.DataFrame()

        min_ts: datetime = bounds[0]
        max_ts: datetime = bounds[1]

        zone_list_sql = ", ".join(str(z) for z in target_zones)
        obs_rows = conn.execute(
            f"""
            SELECT zone_id, hour_ts, pickups
            FROM agg_zone_hourly_demand
            WHERE zone_id IN ({zone_list_sql})
            ORDER BY zone_id, hour_ts;
            """
        ).fetchall()
        obs_df = pl.DataFrame(
            obs_rows,
            schema={"zone_id": pl.Int32, "hour_ts": pl.Datetime("us"), "pickups": pl.Float64},
            orient="row",
        )

        cal_rows = conn.execute(
            """
            SELECT
                d.date,
                d.is_holiday,
                w.precip_in,
                w.snow_in,
                w.tmax_f,
                w.tmin_f
            FROM dim_date d
            LEFT JOIN weather_daily w ON d.date = w.date;
            """
        ).fetchall()
        cal_weather_df = pl.DataFrame(
            cal_rows,
            schema={
                "date": pl.Date,
                "is_holiday": pl.Boolean,
                "precip_in": pl.Float64,
                "snow_in": pl.Float64,
                "tmax_f": pl.Float64,
                "tmin_f": pl.Float64,
            },
            orient="row",
        )

    # Build a dense gap-free (zone_id, hour_ts) spine
    total_hours = int((max_ts - min_ts).total_seconds() // 3600) + 1
    hour_grid = [min_ts + timedelta(hours=h) for h in range(total_hours)]

    spine_df = pl.DataFrame({"zone_id": target_zones}, schema={"zone_id": pl.Int32}).join(
        pl.DataFrame({"hour_ts": hour_grid}, schema={"hour_ts": pl.Datetime("us")}),
        how="cross",
    )

    merged = (
        spine_df.join(
            obs_df.with_columns(
                pl.col("zone_id").cast(pl.Int32),
                pl.col("hour_ts").cast(pl.Datetime("us")),
            ),
            on=["zone_id", "hour_ts"],
            how="left",
        )
        .with_columns(
            pl.col("pickups").fill_null(0).cast(pl.Float64),
            pl.col("hour_ts").dt.date().alias("date"),
        )
        .join(cal_weather_df, on="date", how="left")
        .drop("date")
    )

    return build_causal_hourly_features(merged)


def generate_synthetic_zone_hourly_panel(
    zone_ids: list[int] | None = None,
    num_days: int = 42,
    start_ts: datetime = datetime(2024, 1, 1, 0, 0, 0),
    seed: int = 42,
) -> pl.DataFrame:
    """Generate a realistic multi-zone hourly demand panel for offline backtesting & unit tests.

    Incorporates diurnal rush-hour peaks, weekday/weekend shifts, weather (rain boost),
    holiday drop, and mild upward trend so LightGBM learns genuine structure beyond seasonal naive.
    """
    rng = np.random.default_rng(seed)
    zones = zone_ids or [132, 161, 237]
    total_hours = num_days * 24

    rows: list[dict[str, object]] = []
    for zid in zones:
        base_scale = 80.0 + (zid % 50) * 3.0
        for h_idx in range(total_hours):
            ts = start_ts + timedelta(hours=h_idx)
            hr = ts.hour
            dow = ts.isoweekday()
            is_wknd = dow in (6, 7)
            day_idx = h_idx // 24
            is_holiday = day_idx in (0, 14, 28)

            # Daily weather pattern (rainy bursts every ~5 days)
            precip = 0.45 if (day_idx % 5 == 2) else 0.0
            snow = 1.2 if (day_idx % 13 == 4) else 0.0
            tmax_f = 42.0 + 10.0 * np.sin(2.0 * np.pi * day_idx / 28.0)
            tmin_f = tmax_f - 10.0

            # Diurnal demand curve (morning + evening peaks)
            diurnal = (
                0.55
                + 0.45 * np.exp(-0.5 * ((hr - 8.5) / 2.2) ** 2)
                + 0.75 * np.exp(-0.5 * ((hr - 18.5) / 2.6) ** 2)
            )
            wknd_factor = 0.78 if is_wknd else 1.08
            holiday_factor = 0.55 if is_holiday else 1.0
            weather_factor = 1.0 + 0.35 * (precip > 0) - 0.25 * (snow > 0)
            trend_factor = 1.0 + 0.008 * day_idx

            expected = (
                base_scale
                * diurnal
                * wknd_factor
                * holiday_factor
                * weather_factor
                * trend_factor
            )
            noise = rng.normal(0.0, max(expected * 0.03, 1.0))
            pickups = max(0.0, round(float(expected + noise), 1))

            rows.append(
                {
                    "zone_id": zid,
                    "hour_ts": ts,
                    "pickups": pickups,
                    "is_holiday": is_holiday,
                    "precip_in": precip,
                    "snow_in": snow,
                    "tmax_f": round(float(tmax_f), 2),
                    "tmin_f": round(float(tmin_f), 2),
                }
            )

    raw_df = pl.DataFrame(rows)
    return build_causal_hourly_features(raw_df)
