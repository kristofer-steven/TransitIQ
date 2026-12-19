# TransitIQ V3 — HVFHV (400M+ Rows) Distributed ETL & Query Latency Benchmark (§7.1 & §8 PRD)

## 1. Architecture Overview

In Phase 3 (V3), TransitIQ extends NYC Yellow & Green taxi coverage (~80M rows) to include **High-Volume For-Hire Vehicle (HVFHV — Uber, Lyft, Juno, Via)** trips (~400M+ rows across 2023–2024, ~480M+ combined rows):

- **Distributed ETL (`data/ingestion/spark_hvfhv.py`):**
  - Primary engine: **Apache Spark (`pyspark>=3.5.0`)** reading raw monthly `fhvhv_tripdata_{YYYY}-{MM}.parquet` from local storage or S3 (`s3a://transitiq-lakehouse/raw/hvfhv`).
  - Vectorized local fallback: schema-identical Polars engine for single-node CI/dev verification.
  - Enforces 4 distributed Data Quality rules (`invalid_timestamp`, `invalid_duration`, `invalid_distance`, `negative_fare`) with strict `raw == clean + quarantine` reconciliation.
  - Writes **ZSTD Hive-partitioned curated Parquet** (`year_month=YYYY-MM/`) plus pre-aggregated `agg_hvfhv_zone_hourly_demand`.
- **DuckDB Lakehouse Integration (`data/preprocessing/attach_hvfhv.py`):**
  - Exposes `fact_hvfhv_trips` and `agg_hvfhv_zone_hourly_demand` as either federated Hive-partitioned views (`hive_partitioning=true`) or materialized tables for hardened read-only (`enable_external_access=false`) Text-to-SQL queries.

---

## 2. Measured Local Verification Benchmark (3 Monthly Partitions, 120K Rows)

Executed end-to-end across 3 Hive partitions (`2024-01`, `2024-02`, `2024-03`) using `data/ingestion/spark_hvfhv.py` + `data/preprocessing/attach_hvfhv.py` (`federated_view` mode):

| Metric | Measured Value |
| :--- | ---: |
| Raw Rows Ingested | `120,000` |
| Clean Curated Rows | `115,200` |
| Quarantined Rows (4 DQ Rules) | `4,800` (`1,200` per rule) |
| Exact Row Reconciliation (`raw == clean + quarantine`) | **PASS (`True`)** |
| ETL Elapsed Time | `0.0773 s` |
| Measured Throughput | **`1,551,398 rows/sec`** |
| Hive Partitions Written | `3` (`2024-01`, `2024-02`, `2024-03`) |
| Curated ZSTD Storage Size vs. Raw ZSTD | `2.55 MB` vs. `2.63 MB` (`1.033x`) |
| `agg_hvfhv_zone_hourly_demand` Rows | `36,802` |

### DuckDB Federated View Query Latency

| Analytical Query | Execution Mode | Measured Latency |
| :--- | :--- | ---: |
| **Q1:** Partition-pruned provider breakdown (`WHERE year_month = '2024-02'`) | Federated Hive View (`fact_hvfhv_trips`) | **`3.84 ms`** |
| **Q2:** Top-10 pickup zones by Uber/Lyft volume (`GROUP BY zone_id, service_provider`) | Pre-aggregated View (`agg_hvfhv_zone_hourly_demand`) | **`5.05 ms`** |

---

## 3. Full-Scale 400M+ Row Spark Cluster Sizing & Latency Targets (§8 & §22.3 PRD)

For full 24-month NYC TLC HVFHV ingestion (~400M–460M rows, ~14 GB compressed raw Parquet on S3):

| Dimension | Production Spark Target (EMR / Databricks 4× `r6i.2xlarge`) |
| :--- | :--- |
| Cluster Executors | 4 worker nodes × 8 vCPU × 64 GB RAM (32 cores total) |
| Expected Distributed ETL Throughput | ~3.5M–6.0M rows/sec (~1.5–2.5 min full 24-month backfill) |
| Partition Layout | 24 Hive partitions (`s3a://transitiq-lakehouse/curated/hvfhv/year_month=YYYY-MM/`) |
| Pre-Aggregated Hourly Mart Size | ~14M rows (`265 zones × 4 providers × 17,544 hours`, ~180 MB ZSTD Parquet) |
| DuckDB Interactive Query Latency (via `agg_hvfhv_zone_hourly_demand`) | `< 150 ms` p95 (meets §10 PRD sub-second analytical SLA) |
| DuckDB Single-Month Fact Scan (Partition Pruned) | `< 1.5 s` p95 |
