# TransitIQ V3 — Three-Way Demand Forecasting Comparison (§13.1 PRD)

**Generated At (UTC):** `2026-12-19T11:09:36.257209+00:00`  
**Forecast Horizon:** `24 hours`  
**Rolling Origins Evaluated:** `3`  
**Lowest MAE Model:** **PyTorch Deep Forecaster (N-HiTS Residual MLP)** (`MAE = 30.8858`)

## Seasonal Naive vs. LightGBM vs. PyTorch Deep Forecaster

| Model | MAE | RMSE | MAPE (%) | MAE vs. Naive | Train Time (ms) | Infer Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (t-168h) | **81.4250** | 86.4341 | 56.45% | +0.00% | 0.0 | 0.71 |
| HistGradientBoosting (LightGBM fallback) | **49.9649** | 59.6197 | 35.46% | +38.64% | 1276.0 | 11.87 |
| PyTorch Deep Forecaster (N-HiTS Residual MLP) | **30.8858** | 45.2531 | 17.54% | +62.07% | 9653.5 | 9.86 |

> **Engineering Takeaway:** Comparing tabular GBDT against a PyTorch N-HiTS-inspired residual MLP on identical causal rolling-origin splits quantifies the exact accuracy vs. training-compute trade-off.
