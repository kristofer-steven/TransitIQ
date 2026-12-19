"""Seasonal Naive baseline and LightGBM hourly zone demand forecaster (§6 F-009 PRD)."""

from __future__ import annotations

import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.forecasting.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_causal_hourly_features,
)

DEFAULT_MODEL_PATH = Path("data/processed/models/lgbm_demand_forecaster.pkl")


def _build_gbr_estimator(random_state: int = 42) -> tuple[Any, str]:
    """Return a LightGBM regressor if installed, else sklearn HistGradientBoostingRegressor."""
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=random_state,
            verbose=-1,
        )
        return model, "LightGBM"
    except ImportError:
        model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=random_state,
        )
        return model, "HistGradientBoosting (LightGBM fallback)"


class SeasonalNaiveForecaster:
    """Baseline predicting hourly demand as the same hour & weekday 1 week prior (t - 168h)."""

    model_name = "Seasonal Naive (t-168h)"

    def fit(self, train_df: pl.DataFrame) -> SeasonalNaiveForecaster:
        _ = train_df
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """Return lag_168h (falling back to lag_24h or 0.0 when unavailable)."""
        preds = (
            df.select(
                pl.coalesce([pl.col("lag_168h"), pl.col("lag_24h"), pl.lit(0.0)]).alias("pred")
            )["pred"]
            .to_numpy()
            .astype(np.float64)
        )
        return np.clip(preds, 0.0, None)


class DemandForecaster:
    """Gradient-boosted hourly zone demand forecaster (LightGBM primary)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.estimator, self.model_name = _build_gbr_estimator(random_state=random_state)
        self.is_fitted = False

    def _to_feature_matrix(self, df: pl.DataFrame) -> np.ndarray:
        selected = df.select([pl.col(c).cast(pl.Float64) for c in FEATURE_COLUMNS])
        return selected.to_numpy()

    def fit(self, train_df: pl.DataFrame) -> DemandForecaster:
        """Train the forecaster on rows with valid causal lag features."""
        clean_train = train_df.filter(
            pl.col("lag_168h").is_not_null() & pl.col(TARGET_COLUMN).is_not_null()
        )
        if clean_train.height < 10:
            # Fallback to lag_24h if history is shorter than 1 week
            clean_train = train_df.filter(
                pl.col("lag_24h").is_not_null() & pl.col(TARGET_COLUMN).is_not_null()
            )
        if clean_train.height == 0:
            raise ValueError("Insufficient training rows with causal lag features.")

        x_train = self._to_feature_matrix(clean_train)
        y_train = clean_train[TARGET_COLUMN].to_numpy().astype(np.float64)
        self.estimator.fit(x_train, y_train)
        self.is_fitted = True
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """Predict non-negative hourly pickup counts for each row in `df`."""
        if not self.is_fitted:
            raise RuntimeError("DemandForecaster must be fitted before calling predict().")
        x_eval = self._to_feature_matrix(df)
        raw_preds = np.asarray(self.estimator.predict(x_eval), dtype=np.float64)
        return np.clip(raw_preds, 0.0, None)

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        """Persist the fitted forecaster to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> DemandForecaster:
        """Load a previously persisted DemandForecaster."""
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected DemandForecaster artifact, got {type(obj).__name__}")
        return obj


def forecast_zone_horizon(
    history_df: pl.DataFrame,
    zone_id: int,
    origin: datetime,
    horizon_hours: int = 24,
    model: DemandForecaster | SeasonalNaiveForecaster | None = None,
) -> list[dict[str, Any]]:
    """Forecast the next `horizon_hours` hourly pickups for `zone_id` starting at `origin`."""
    zone_hist = history_df.filter(
        (pl.col("zone_id") == int(zone_id)) & (pl.col("hour_ts") < origin)
    ).sort("hour_ts")

    if zone_hist.height == 0:
        return [
            {
                "hour_ts": (origin + timedelta(hours=h)).isoformat(),
                "predicted_trips": 0.0,
            }
            for h in range(horizon_hours)
        ]

    # Build future rows for [origin, origin + horizon_hours - 1]
    last_row = zone_hist.row(-1, named=True)
    future_rows = [
        {
            "zone_id": int(zone_id),
            "hour_ts": origin + timedelta(hours=h),
            "pickups": None,
            "is_holiday": False,
            "precip_in": float(last_row.get("precip_in") or 0.0),
            "snow_in": float(last_row.get("snow_in") or 0.0),
            "tmax_f": float(last_row.get("tmax_f") or 55.0),
            "tmin_f": float(last_row.get("tmin_f") or 40.0),
        }
        for h in range(horizon_hours)
    ]

    base_cols = [
        "zone_id",
        "hour_ts",
        "pickups",
        "is_holiday",
        "precip_in",
        "snow_in",
        "tmax_f",
        "tmin_f",
    ]
    hist_base = zone_hist.select(
        [
            pl.col("zone_id").cast(pl.Int32),
            pl.col("hour_ts").cast(pl.Datetime("us")),
            pl.col("pickups").cast(pl.Float64),
            pl.col("is_holiday").cast(pl.Boolean),
            pl.col("precip_in").cast(pl.Float64),
            pl.col("snow_in").cast(pl.Float64),
            pl.col("tmax_f").cast(pl.Float64),
            pl.col("tmin_f").cast(pl.Float64),
        ]
    )
    future_base = pl.DataFrame(
        future_rows,
        schema={
            "zone_id": pl.Int32,
            "hour_ts": pl.Datetime("us"),
            "pickups": pl.Float64,
            "is_holiday": pl.Boolean,
            "precip_in": pl.Float64,
            "snow_in": pl.Float64,
            "tmax_f": pl.Float64,
            "tmin_f": pl.Float64,
        },
    ).select(base_cols)

    combined = build_causal_hourly_features(pl.concat([hist_base, future_base], how="vertical"))
    future_featured = combined.filter(pl.col("hour_ts") >= origin).sort("hour_ts")

    active_model: DemandForecaster | SeasonalNaiveForecaster
    if model is not None:
        active_model = model
    else:
        if zone_hist.height >= 48:
            trained = DemandForecaster()
            trained.fit(zone_hist)
            active_model = trained
        else:
            active_model = SeasonalNaiveForecaster()

    preds = active_model.predict(future_featured)
    return [
        {
            "hour_ts": ts.isoformat(),
            "predicted_trips": round(float(pred), 2),
        }
        for ts, pred in zip(future_featured["hour_ts"].to_list(), preds, strict=True)
    ]
