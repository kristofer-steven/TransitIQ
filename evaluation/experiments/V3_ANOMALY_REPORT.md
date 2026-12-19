# V3 Urban Mobility Anomaly Detection Report (§13.2 PRD)

## 1. Experimental Setup
- **Zones Evaluated:** `[132, 138, 161, 230, 237]` (5 high-volume NYC zones)
- **Training / Baseline Window:** `2024-11-06` to `2024-12-17`
- **Held-Out Evaluation Window:** `2024-12-18` to `2024-12-31` (`10.0` zone-weeks)
- **Controlled Synthetic Injections:** `15` windows (`58` hourly points; drops -45% to -80% & spikes +85% to +135%, 2–5h duration)
- **Curated NYC Event Calendar:** `20` verified 2023–2024 events loaded from `data/schemas/events.yaml`

## 2. Quantitative Benchmark (Synthetic Injection)

| Detector | Precision | Recall | F1 | FPR (per zone-week) | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `forecast_residual` | 0.7532 | 1.0000 | **0.8593** | 1.90 | 58 | 19 | 0 |
| `stl_robust_zscore` | 0.2239 | 1.0000 | **0.3659** | 20.10 | 58 | 201 | 0 |
| `isolation_forest` | 0.2603 | 0.3276 | **0.2901** | 5.40 | 19 | 54 | 39 |

**Top Performing Detector:** `forecast_residual` (F1 = **0.8593**, Precision = 0.7532, Recall = 1.0000, FPR = 1.90 per zone-week).

## 3. Qualitative Event Calendar Alignment (Primary Detector)

| Entity | Timestamp | Actual | Expected | Deviation | Severity | Event Context |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Zone 138 | `2024-12-25T19:00:00` | 857.3 | 345.7 | +148.0% | `critical` | Christmas Day 2024 (holiday) |
| Zone 138 | `2024-12-25T20:00:00` | 786.4 | 336.2 | +133.9% | `critical` | Christmas Day 2024 (holiday) |
| Zone 138 | `2024-12-25T21:00:00` | 677.0 | 305.3 | +121.7% | `critical` | Christmas Day 2024 (holiday) |
| Zone 138 | `2024-12-25T22:00:00` | 552.7 | 277.1 | +99.5% | `critical` | Christmas Day 2024 (holiday) |
| Zone 138 | `2024-12-30T14:00:00` | 54.1 | 235.1 | -77.0% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
| Zone 138 | `2024-12-30T15:00:00` | 62.0 | 256.7 | -75.9% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
| Zone 230 | `2024-12-30T15:00:00` | 399.1 | 238.6 | +67.3% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
| Zone 138 | `2024-12-30T17:00:00` | 84.6 | 331.7 | -74.5% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
| Zone 138 | `2024-12-30T16:00:00` | 75.8 | 290.1 | -73.9% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
| Zone 230 | `2024-12-30T14:00:00` | 366.2 | 220.2 | +66.3% | `critical` | Year-End Holiday Week Travel Surge (major_event) |
