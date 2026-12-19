# TransitIQ V2 — Hourly Zone Demand Forecasting Backtest Report

**Generated At (UTC):** `2026-12-19T08:05:46.402712+00:00`  
**Forecast Horizon:** `24 hours`  
**Rolling Origins Evaluated:** `3`  
**MAE Improvement vs. Seasonal Naive:** **38.64%** (V2 Target >= 15%: `True`)

## Model Comparison (§13.1 PRD)

| Model | MAE | RMSE | MAPE (actual >= 10) | Eval Points |
| :--- | ---: | ---: | ---: | ---: |
| Seasonal Naive (t-168h) | 81.4250 | 86.4341 | 56.45% | 216 |
| **HistGradientBoosting (LightGBM fallback)** | **49.9649** | **59.6197** | **35.46%** | 216 |

> **Limitation (§13.1 PRD):** Weather features use observed Central Park daily weather as a perfect-forecast proxy.
