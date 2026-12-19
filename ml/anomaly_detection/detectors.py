"""Three complementary urban mobility anomaly detectors (§6 F-010 PRD).

1. ForecastResidualDetector (Primary): residuals from DemandForecaster + robust MAD z-score.
2. STLRobustZScoreDetector: seasonal-trend decomposition (168h weekly / 7d daily) + robust z-score.
3. IsolationForestDetector: unsupervised scikit-learn IsolationForest over demand/weather features.

All detectors support both `(zone, hour)` and `(borough, day)` granularities.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

from ml.anomaly_detection.schemas import (
    AnomalyDetectionSummary,
    AnomalyEvent,
    CalendarEvent,
    classify_severity,
    load_events_calendar,
    match_event_context,
)
from ml.forecasting.features import build_causal_hourly_features
from ml.forecasting.models import DemandForecaster, SeasonalNaiveForecaster

DEFAULT_ZONE_BOROUGH_MAP: dict[int, str] = {
    132: "Queens",  # JFK Airport
    138: "Queens",  # LaGuardia Airport
    161: "Manhattan",  # Midtown Center
    162: "Manhattan",  # Midtown East
    163: "Manhattan",  # Midtown North
    164: "Manhattan",  # Midtown South
    186: "Manhattan",  # Penn Station
    230: "Manhattan",  # Times Sq/Theatre District
    236: "Manhattan",  # Upper East Side North
    237: "Manhattan",  # Upper East Side South
    79: "Manhattan",  # East Village
    48: "Manhattan",  # Clinton East
    68: "Manhattan",  # East Chelsea
    142: "Manhattan",  # Lincoln Square East
    234: "Manhattan",  # Union Sq
    239: "Manhattan",  # Upper West Side South
    249: "Manhattan",  # West Village
    170: "Manhattan",  # Murray Hill
    107: "Manhattan",  # Gramercy
    238: "Manhattan",  # Upper West Side North
    181: "Brooklyn",  # Park Slope
    61: "Brooklyn",  # Crown Heights North
    7: "Queens",  # Astoria
    42: "Manhattan",  # Central Harlem North
    116: "Manhattan",  # Hamilton Heights
    168: "Bronx",  # Mott Haven
    247: "Bronx",  # West Concourse
    221: "Staten Island",  # Stapleton
}


def _robust_z_scores(values: np.ndarray, floor_scale: float = 1.0) -> np.ndarray:
    """Compute robust z-scores using median and MAD (1.4826 * MAD)."""
    if values.size == 0:
        return np.array([], dtype=np.float64)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = max(1.4826 * mad, floor_scale)
    return (values - med) / scale


def aggregate_to_borough_daily(
    hourly_df: pl.DataFrame,
    zone_borough_map: dict[int, str] | None = None,
) -> pl.DataFrame:
    """Aggregate a zone-hourly panel into a (borough, day_ts) daily panel."""
    if hourly_df.is_empty():
        return pl.DataFrame(
            schema={
                "borough": pl.Utf8,
                "day_ts": pl.Datetime,
                "pickups": pl.Float64,
                "precip_in": pl.Float64,
                "snow_in": pl.Float64,
                "is_holiday": pl.Int32,
            }
        )

    df = hourly_df
    if "borough" not in df.columns:
        mapping = zone_borough_map or DEFAULT_ZONE_BOROUGH_MAP
        borough_expr = (
            pl.col("zone_id")
            .cast(pl.Int32)
            .replace_strict(mapping, default="Manhattan", return_dtype=pl.Utf8)
            .alias("borough")
        )
        df = df.with_columns(borough_expr)

    if "precip_in" not in df.columns:
        df = df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("precip_in"))
    if "snow_in" not in df.columns:
        df = df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("snow_in"))
    if "is_holiday" not in df.columns:
        df = df.with_columns(pl.lit(0, dtype=pl.Int32).alias("is_holiday"))

    daily = (
        df.with_columns(pl.col("hour_ts").dt.truncate("1d").alias("day_ts"))
        .group_by(["borough", "day_ts"])
        .agg(
            pl.col("pickups").cast(pl.Float64).sum().alias("pickups"),
            pl.col("precip_in").cast(pl.Float64).max().alias("precip_in"),
            pl.col("snow_in").cast(pl.Float64).max().alias("snow_in"),
            pl.col("is_holiday").cast(pl.Int32).max().alias("is_holiday"),
        )
        .sort(["borough", "day_ts"])
    )
    return daily


def _build_anomaly_event(
    *,
    level: Literal["zone", "borough"],
    entity_id: str,
    entity_name: str,
    timestamp: datetime,
    actual: float,
    expected: float,
    z_score: float,
    method: str,
    events: list[CalendarEvent],
) -> AnomalyEvent:
    denom = max(abs(expected), 1.0)
    dev_pct = (actual - expected) / denom
    direction: Literal["drop", "spike"] = "drop" if actual < expected else "spike"
    severity = classify_severity(abs(z_score), abs(dev_pct))
    return AnomalyEvent(
        level=level,
        entity_id=entity_id,
        entity_name=entity_name,
        timestamp=timestamp,
        actual=round(float(actual), 2),
        expected=round(float(expected), 2),
        deviation_pct=round(float(dev_pct), 4),
        z_score=round(float(z_score), 3),
        severity=severity,
        direction=direction,
        method=method,
        possible_event_context=match_event_context(timestamp, events=events),
    )


class ForecastResidualDetector:
    """Primary detector: forecast residuals normalized via robust MAD z-score (§6 F-010)."""

    method_name: str = "forecast_residual"

    def __init__(
        self,
        *,
        z_threshold: float = 3.5,
        min_deviation_pct: float = 0.25,
        min_volume: float = 10.0,
        forecaster: DemandForecaster | None = None,
    ) -> None:
        self.z_threshold = z_threshold
        self.min_deviation_pct = min_deviation_pct
        self.min_volume = min_volume
        self.forecaster = forecaster

    def detect(
        self,
        hourly_df: pl.DataFrame,
        *,
        level: Literal["zone", "borough"] = "zone",
        eval_start: datetime | None = None,
        events: list[CalendarEvent] | None = None,
    ) -> AnomalyDetectionSummary:
        calendar = events if events is not None else load_events_calendar()
        if hourly_df.is_empty():
            return AnomalyDetectionSummary(
                level=level,
                method=self.method_name,
                total_points_evaluated=0,
                anomalies_detected=0,
                anomalies=[],
            )

        if level == "borough":
            return self._detect_borough(hourly_df, eval_start=eval_start, events=calendar)
        return self._detect_zone(hourly_df, eval_start=eval_start, events=calendar)

    def _detect_zone(
        self,
        hourly_df: pl.DataFrame,
        *,
        eval_start: datetime | None,
        events: list[CalendarEvent],
    ) -> AnomalyDetectionSummary:
        feat_df = build_causal_hourly_features(hourly_df)
        valid_df = feat_df.drop_nulls(subset=["lag_24h", "lag_168h"])
        if valid_df.is_empty():
            valid_df = feat_df.with_columns(
                pl.col("lag_24h").fill_null(pl.col("pickups").median().over("zone_id")),
                pl.col("lag_168h").fill_null(pl.col("pickups").median().over("zone_id")),
            )

        # Fit forecaster strictly on pre-eval history when eval_start is provided
        if self.forecaster is not None:
            model = self.forecaster
        else:
            train_df = (
                valid_df.filter(pl.col("hour_ts") < eval_start)
                if eval_start is not None
                else valid_df
            )
            if train_df.height >= 200:
                model = DemandForecaster(random_state=42)
                model.fit(train_df)
            else:
                model = SeasonalNaiveForecaster()

        eval_df = (
            valid_df.filter(pl.col("hour_ts") >= eval_start)
            if eval_start is not None
            else valid_df
        )
        if eval_df.is_empty():
            return AnomalyDetectionSummary(
                level="zone",
                method=self.method_name,
                total_points_evaluated=0,
                anomalies_detected=0,
                anomalies=[],
            )

        preds = model.predict(eval_df)
        scored = eval_df.with_columns(
            pl.Series("expected", preds, dtype=pl.Float64),
            (pl.col("pickups") - pl.Series("expected", preds, dtype=pl.Float64)).alias("residual"),
        )

        # Compute per-zone robust scale using history residuals when available, else eval residuals
        anomalies: list[AnomalyEvent] = []
        for zone_id, group in scored.group_by("zone_id", maintain_order=True):
            zid = int(zone_id[0]) if isinstance(zone_id, tuple) else int(zone_id)
            residuals = group["residual"].to_numpy()
            expected_arr = group["expected"].to_numpy()
            actual_arr = group["pickups"].to_numpy()
            ts_list = group["hour_ts"].to_list()

            floor_scale = max(float(np.median(np.abs(expected_arr))) * 0.05, 2.0)
            z_scores = _robust_z_scores(residuals, floor_scale=floor_scale)

            for idx, z in enumerate(z_scores):
                actual = float(actual_arr[idx])
                expected = float(expected_arr[idx])
                dev_pct = (actual - expected) / max(abs(expected), 1.0)
                if (
                    abs(z) >= self.z_threshold
                    and abs(dev_pct) >= self.min_deviation_pct
                    and max(actual, expected) >= self.min_volume
                ):
                    anomalies.append(
                        _build_anomaly_event(
                            level="zone",
                            entity_id=str(zid),
                            entity_name=f"Zone {zid}",
                            timestamp=ts_list[idx],
                            actual=actual,
                            expected=expected,
                            z_score=float(z),
                            method=self.method_name,
                            events=events,
                        )
                    )

        anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
        return AnomalyDetectionSummary(
            level="zone",
            method=self.method_name,
            total_points_evaluated=scored.height,
            anomalies_detected=len(anomalies),
            anomalies=anomalies,
        )

    def _detect_borough(
        self,
        hourly_df: pl.DataFrame,
        *,
        eval_start: datetime | None,
        events: list[CalendarEvent],
    ) -> AnomalyDetectionSummary:
        daily = aggregate_to_borough_daily(hourly_df)
        daily = daily.with_columns(
            pl.col("pickups").shift(7).over("borough").alias("lag_7d"),
            pl.col("pickups")
            .shift(1)
            .rolling_median(window_size=14, min_samples=1)
            .over("borough")
            .alias("roll_med_14d"),
        ).with_columns(
            pl.coalesce(["lag_7d", "roll_med_14d", "pickups"]).alias("expected"),
        )

        eval_df = (
            daily.filter(pl.col("day_ts") >= eval_start) if eval_start is not None else daily
        )
        anomalies: list[AnomalyEvent] = []
        for borough_key, group in eval_df.group_by("borough", maintain_order=True):
            borough = str(borough_key[0]) if isinstance(borough_key, tuple) else str(borough_key)
            actual_arr = group["pickups"].to_numpy()
            expected_arr = group["expected"].to_numpy()
            residuals = actual_arr - expected_arr
            ts_list = group["day_ts"].to_list()

            floor_scale = max(float(np.median(np.abs(expected_arr))) * 0.04, 10.0)
            z_scores = _robust_z_scores(residuals, floor_scale=floor_scale)

            for idx, z in enumerate(z_scores):
                actual = float(actual_arr[idx])
                expected = float(expected_arr[idx])
                dev_pct = (actual - expected) / max(abs(expected), 1.0)
                if (
                    abs(z) >= self.z_threshold
                    and abs(dev_pct) >= self.min_deviation_pct
                    and max(actual, expected) >= self.min_volume
                ):
                    anomalies.append(
                        _build_anomaly_event(
                            level="borough",
                            entity_id=borough,
                            entity_name=borough,
                            timestamp=ts_list[idx],
                            actual=actual,
                            expected=expected,
                            z_score=float(z),
                            method=self.method_name,
                            events=events,
                        )
                    )

        anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
        return AnomalyDetectionSummary(
            level="borough",
            method=self.method_name,
            total_points_evaluated=eval_df.height,
            anomalies_detected=len(anomalies),
            anomalies=anomalies,
        )


class STLRobustZScoreDetector:
    """Detector 2: Seasonal-Trend decomposition (168h weekly / 7d daily) + robust MAD z-score."""

    method_name: str = "stl_robust_zscore"

    def __init__(
        self,
        *,
        z_threshold: float = 3.5,
        min_deviation_pct: float = 0.25,
        min_volume: float = 10.0,
    ) -> None:
        self.z_threshold = z_threshold
        self.min_deviation_pct = min_deviation_pct
        self.min_volume = min_volume

    def detect(
        self,
        hourly_df: pl.DataFrame,
        *,
        level: Literal["zone", "borough"] = "zone",
        eval_start: datetime | None = None,
        events: list[CalendarEvent] | None = None,
    ) -> AnomalyDetectionSummary:
        calendar = events if events is not None else load_events_calendar()
        if hourly_df.is_empty():
            return AnomalyDetectionSummary(
                level=level,
                method=self.method_name,
                total_points_evaluated=0,
                anomalies_detected=0,
                anomalies=[],
            )

        if level == "borough":
            df = aggregate_to_borough_daily(hourly_df).with_columns(
                pl.col("day_ts").dt.weekday().alias("season_slot"),
                pl.col("borough").alias("entity_key"),
                pl.col("day_ts").alias("ts"),
            )
            trend_window = 14
        else:
            df = hourly_df.sort(["zone_id", "hour_ts"]).with_columns(
                (
                    (pl.col("hour_ts").dt.weekday().cast(pl.Int32) - 1) * 24
                    + pl.col("hour_ts").dt.hour().cast(pl.Int32)
                ).alias("season_slot"),
                pl.col("zone_id").cast(pl.Utf8).alias("entity_key"),
                pl.col("hour_ts").alias("ts"),
                pl.col("pickups").cast(pl.Float64),
            )
            trend_window = 168

        anomalies: list[AnomalyEvent] = []
        total_eval = 0

        for entity_tuple, group in df.group_by("entity_key", maintain_order=True):
            entity_id = (
                str(entity_tuple[0]) if isinstance(entity_tuple, tuple) else str(entity_tuple)
            )
            g = group.sort("ts")
            y = g["pickups"].to_numpy().astype(np.float64)
            slots = g["season_slot"].to_numpy()
            ts_list = g["ts"].to_list()

            # Robust trend via centered rolling median
            win = min(trend_window, max(3, y.size // 2))
            trend = (
                pl.Series("y", y)
                .rolling_median(window_size=win, min_samples=1, center=True)
                .to_numpy()
            )
            detrended = y - trend

            # Periodic seasonal profile (median per hour-of-week or day-of-week slot)
            seasonal = np.zeros_like(y)
            for slot in np.unique(slots):
                mask = slots == slot
                seasonal[mask] = float(np.median(detrended[mask]))

            expected_arr = np.maximum(trend + seasonal, 0.0)
            residuals = y - expected_arr

            eval_mask = (
                np.array([ts >= eval_start for ts in ts_list], dtype=bool)
                if eval_start is not None
                else np.ones(y.size, dtype=bool)
            )
            total_eval += int(np.sum(eval_mask))

            floor_scale = max(float(np.median(np.abs(expected_arr))) * 0.05, 2.0)
            # Fit robust scale on full series (median & MAD are breakdown-resistant up to 50%)
            z_scores = _robust_z_scores(residuals, floor_scale=floor_scale)

            for idx in np.where(eval_mask)[0]:
                z = float(z_scores[idx])
                actual = float(y[idx])
                expected = float(expected_arr[idx])
                dev_pct = (actual - expected) / max(abs(expected), 1.0)
                if (
                    abs(z) >= self.z_threshold
                    and abs(dev_pct) >= self.min_deviation_pct
                    and max(actual, expected) >= self.min_volume
                ):
                    anomalies.append(
                        _build_anomaly_event(
                            level=level,
                            entity_id=entity_id,
                            entity_name=(
                                f"Zone {entity_id}" if level == "zone" else entity_id
                            ),
                            timestamp=ts_list[idx],
                            actual=actual,
                            expected=expected,
                            z_score=z,
                            method=self.method_name,
                            events=calendar,
                        )
                    )

        anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
        return AnomalyDetectionSummary(
            level=level,
            method=self.method_name,
            total_points_evaluated=total_eval,
            anomalies_detected=len(anomalies),
            anomalies=anomalies,
        )


class IsolationForestDetector:
    """Detector 3: Unsupervised IsolationForest over demand, calendar, and weather features."""

    method_name: str = "isolation_forest"

    def __init__(
        self,
        *,
        contamination: float = 0.02,
        min_deviation_pct: float = 0.25,
        min_volume: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.min_deviation_pct = min_deviation_pct
        self.min_volume = min_volume
        self.random_state = random_state

    def detect(
        self,
        hourly_df: pl.DataFrame,
        *,
        level: Literal["zone", "borough"] = "zone",
        eval_start: datetime | None = None,
        events: list[CalendarEvent] | None = None,
    ) -> AnomalyDetectionSummary:
        calendar = events if events is not None else load_events_calendar()
        if hourly_df.is_empty():
            return AnomalyDetectionSummary(
                level=level,
                method=self.method_name,
                total_points_evaluated=0,
                anomalies_detected=0,
                anomalies=[],
            )

        if level == "borough":
            df = aggregate_to_borough_daily(hourly_df).with_columns(
                pl.col("day_ts").dt.weekday().cast(pl.Float64).alias("day_of_week"),
                pl.lit(0.0, dtype=pl.Float64).alias("hour"),
                pl.col("pickups").shift(1).over("borough").alias("lag_24h"),
                pl.col("pickups").shift(7).over("borough").alias("lag_168h"),
                pl.col("borough").alias("entity_key"),
                pl.col("day_ts").alias("ts"),
            )
        else:
            df = build_causal_hourly_features(hourly_df).with_columns(
                pl.col("zone_id").cast(pl.Utf8).alias("entity_key"),
                pl.col("hour_ts").alias("ts"),
            )

        anomalies: list[AnomalyEvent] = []
        total_eval = 0

        feature_cols = [
            "pickups",
            "hour",
            "day_of_week",
            "lag_24h",
            "lag_168h",
            "precip_in",
            "snow_in",
        ]

        for entity_tuple, group in df.group_by("entity_key", maintain_order=True):
            entity_id = (
                str(entity_tuple[0]) if isinstance(entity_tuple, tuple) else str(entity_tuple)
            )
            g = group.sort("ts")
            med_pickups = float(g["pickups"].median() or 0.0)
            g = g.with_columns(
                pl.col("lag_24h").fill_null(med_pickups),
                pl.col("lag_168h").fill_null(med_pickups),
                (
                    pl.col("pickups") - pl.coalesce(["lag_168h", "lag_24h"]).fill_null(med_pickups)
                ).alias("delta_seasonal"),
            )

            if g.height < 20:
                continue

            ts_list = g["ts"].to_list()
            eval_mask = (
                np.array([ts >= eval_start for ts in ts_list], dtype=bool)
                if eval_start is not None
                else np.ones(g.height, dtype=bool)
            )
            total_eval += int(np.sum(eval_mask))

            x_all = np.column_stack(
                [
                    g.select(feature_cols).to_numpy().astype(np.float64),
                    g["delta_seasonal"].to_numpy().astype(np.float64),
                ]
            )
            train_mask = ~eval_mask if eval_start is not None and np.sum(~eval_mask) >= 24 else None
            x_fit = x_all[train_mask] if train_mask is not None else x_all

            clf = IsolationForest(
                n_estimators=120,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=1,
            )
            clf.fit(x_fit)
            preds = clf.predict(x_all)
            decision_scores = clf.decision_function(x_all)
            # Invert decision_function so higher magnitude = more anomalous
            norm_scores = _robust_z_scores(-decision_scores, floor_scale=0.05)

            actual_arr = g["pickups"].to_numpy().astype(np.float64)
            expected_arr = (
                g.select(pl.coalesce(["lag_168h", "lag_24h"]).fill_null(med_pickups))
                .to_numpy()
                .ravel()
                .astype(np.float64)
            )

            for idx in np.where(eval_mask)[0]:
                if preds[idx] != -1:
                    continue
                actual = float(actual_arr[idx])
                expected = float(expected_arr[idx])
                dev_pct = (actual - expected) / max(abs(expected), 1.0)
                if (
                    abs(dev_pct) >= self.min_deviation_pct
                    and max(actual, expected) >= self.min_volume
                ):
                    signed_z = (
                        -abs(float(norm_scores[idx]))
                        if actual < expected
                        else abs(float(norm_scores[idx]))
                    )
                    anomalies.append(
                        _build_anomaly_event(
                            level=level,
                            entity_id=entity_id,
                            entity_name=(
                                f"Zone {entity_id}" if level == "zone" else entity_id
                            ),
                            timestamp=ts_list[idx],
                            actual=actual,
                            expected=expected,
                            z_score=signed_z,
                            method=self.method_name,
                            events=calendar,
                        )
                    )

        anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
        return AnomalyDetectionSummary(
            level=level,
            method=self.method_name,
            total_points_evaluated=total_eval,
            anomalies_detected=len(anomalies),
            anomalies=anomalies,
        )
