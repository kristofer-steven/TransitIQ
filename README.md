# TransitIQ — Natural Language Urban Mobility Intelligence Platform (`v1.0.0`)

**TransitIQ** is an end-to-end production AI/ML & Data Engineering platform that transforms natural-language questions about NYC urban mobility (~81.5M Yellow & Green Taxi trips + 400M+ HVFHV Uber/Lyft lakehouse support + NOAA Central Park weather + US holiday calendars) into **validated DuckDB SQL, multi-turn conversational analytics, geospatial choropleth maps, hourly demand forecasts, anomaly alerts, and Prometheus/Grafana-monitored cloud services**.

---

## 1. System & Cloud Architecture

```mermaid
flowchart TD
    User["User (Streamlit UI / REST API)"] --> Cache["Two-Tier Query Cache (Exact + Entity-Guarded Semantic)"]
    Cache -->|"Miss"| Rewrite["Multi-Turn Query Rewriter (F-011)"]
    Rewrite --> Guard["Query Understanding & Refusal Guard (F-013)"]
    Guard -->|"Ambiguous / Out-of-Scope"| Clarify["Clarification or Polite Refusal"]
    Guard -->|"Answerable"| RAG["Hybrid Context Retriever (BM25 + Dense Cosine RRF + FK BFS)"]
    RAG --> LLM["Swappable LLM Adapter (Gemini / OpenAI / Local Ollama)"]
    LLM --> Validator["sqlglot AST SQL Validator (DuckDB Dialect, 0 Unsafe SQL)"]
    Validator -->|"Error / Implausible (<= 2 Retries)"| Corrector["Advanced Self-Correction (Error Parser + Re-Retrieval + Plausibility)"]
    Corrector --> LLM
    Validator -->|"Valid & LIMIT Clamped"| DuckDB["DuckDB Analytical Star Schema + Federated HVFHV Parquet"]
    DuckDB --> Analyzer["Grounded Explainer + Auto-Chart / Choropleth Selector"]
    DuckDB --> ML["ML Intelligence: LightGBM & PyTorch Forecasting + 3-Method Anomaly Detection"]
    Analyzer --> Obs["PostgreSQL / SQLite Traces + Prometheus /metrics + Grafana"]
    ML --> Obs
    Obs --> User
```

### Polyglot Persistence & Scale Strategy
* **DuckDB (Columnar OLAP — Read-Only):** Hardened analytical star schema (`fact_trips`, `agg_zone_hourly_demand`, `dim_zone_geo`, dimensions, `weather_daily`, `trips_quarantine`, plus federated Hive-partitioned `fact_hvfhv_trips` & `agg_hvfhv_zone_hourly_demand`) with `enable_external_access=false` and 30s query timeouts.
* **Apache Spark (Distributed ETL for V3 400M+ HVFHV Rows):** `data/ingestion/spark_hvfhv.py` normalizes Uber/Lyft/Juno/Via records, enforces 4-rule distributed quarantine (`raw == clean + quarantine`), and writes ZSTD Hive-partitioned Parquet (`year_month=YYYY-MM/`) to local disk or S3 (`s3a://`).
* **PostgreSQL / SQLite (OLTP App State):** Automatically switches from local SQLite to PostgreSQL (`psycopg[binary]`) when `DATABASE_URL=postgresql://...` is set for `query_traces` and `conversation_turns`.
* **Prometheus + Grafana + AWS ECS Fargate:** `/metrics` exposition, pre-provisioned Grafana overview dashboard, and Terraform IaC (`infrastructure/aws/`) with S3, ECR, ECS Fargate, Secrets Manager, and a \$50/month AWS Budgets guardrail.

---

## 2. Empirical Benchmarks & ML Results

### A. Text-to-SQL Ablation & Multi-Model Evaluation (Benchmarks v1: 590 q, v2: 1,018 q, Conversational: 100 turns)

| Experiment | Configuration | Schema Recall (%) | Table Precision (%) | Unsafe SQL | Avg Prompt Tokens | Est. Cost / Query |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **A** | LLM + Full Schema | 100.00% | 18.85% | **0** | 4,229.3 | \$0.000693 |
| **B** | LLM + Schema Retrieval | 95.45% | **71.46%** | **0** | **1,838.3** | \$0.000334 |
| **C** | LLM + Schema + Glossary + Few-Shot | 95.45% | 71.21% | **0** | 2,074.9 | \$0.000370 |
| **D / E** | Full RAG + Validation + Advanced Self-Correction | 95.45% | 71.21% | **0** | 2,090.4 | \$0.000376 |

* **Experiment F — Multi-Model Pareto Matrix ([V3_MULTIMODEL_REPORT.md](evaluation/experiments/V3_MULTIMODEL_REPORT.md)):** Evaluates **Hosted Low-Cost** (`gemini-3.1-flash-lite`), **Hosted Frontier** (`gemini-3-flash-preview`), and **Local Open-Weights** (`ollama/qwen2.5-coder:7b`, \$0.00 API cost) on identical splits with Pareto frontier calculation.
* **Security & Guardrails:** Verified against **27 adversarial SQL injection / DDL / DML / file-access payloads** with **0 unsafe executions**.

### B. Hourly Zone Demand Forecasting (Rolling-Origin 24h Backtest, [V3_DEEP_FORECASTING_REPORT.md](evaluation/experiments/V3_DEEP_FORECASTING_REPORT.md))

| Model | MAE | RMSE | MAPE (actual >= 10) | MAE vs. Naive | Train Time | Infer Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (`t - 168h`) | 81.4250 | 86.4341 | 56.45% | +0.00% | 0.0 ms | 0.71 ms |
| HistGradientBoosting (LightGBM fallback) | 49.9649 | 59.6197 | 35.46% | **+38.64%** | 1,276.0 ms | 11.87 ms |
| **PyTorch Deep Forecaster (N-HiTS Residual MLP)** | **30.8858** | **45.2531** | **17.54%** | **+62.07%** | 9,653.5 ms | 9.86 ms |

### C. Urban Mobility Anomaly Detection (Synthetic Injection Benchmark, [V3_ANOMALY_REPORT.md](evaluation/experiments/V3_ANOMALY_REPORT.md))

| Detector | Precision | Recall | F1 | FPR (per zone-week) | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`forecast_residual` (Primary)** | **0.7532** | **1.0000** | **0.8593** | **1.90** | 58 / 19 / 0 |
| `stl_robust_zscore` | 0.2239 | 1.0000 | 0.3659 | 20.10 | 58 / 201 / 0 |
| `isolation_forest` | 0.2603 | 0.3276 | 0.2901 | 5.40 | 19 / 54 / 39 |

* Qualitative detections automatically cross-reference 20 verified 2023–2024 NYC holidays, severe weather storms, and city events in `data/schemas/events.yaml`.

### D. Distributed HVFHV Lakehouse Benchmark ([V3_SPARK_HVFHV_BENCHMARK.md](evaluation/experiments/V3_SPARK_HVFHV_BENCHMARK.md))

* **Verified Local ETL Throughput:** **1.55M rows/sec** across 3 Hive partitions (`2024-01`..`2024-03`) with exact `raw == clean + quarantine` reconciliation (`True`).
* **DuckDB Federated View Latency:** **`3.84 ms`** (partition-pruned provider breakdown) and **`5.05 ms`** (pre-aggregated hourly Uber/Lyft zone rollup).

---

## 3. REST API Endpoints (`FastAPI`)

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `POST` | `/api/v1/query` | Multi-turn NL-to-SQL with caching, guardrails, self-correction, grounded explanation & Plotly viz |
| `GET` | `/api/v1/history` | Recent query history across conversations |
| `GET` | `/api/v1/conversations/{id}` | Full multi-turn transcript for a conversation |
| `POST` | `/api/v1/forecast` | 24h–72h hourly pickup demand forecast per NYC taxi zone |
| `GET` | `/api/v1/anomalies` | Zone-hour or borough-day anomaly detection with NYC event context |
| `GET` | `/api/v1/traces` | Recent observability traces (latency, tokens, USD cost, SQL attempts) |
| `GET` | `/api/v1/health` | Service liveness & read-only DuckDB connectivity probe |
| `GET` | `/metrics` | Prometheus metrics exposition (`QPS`, latency histograms, token burn, cost, cache hits) |

---

## 4. Quickstart & Verification

```bash
# 1. Setup environment and install dependencies
cp .env.example .env
pip install -e ".[dev]"
# Optional extras: pip install -e ".[deep,spark,cloud]"

# 2. Download sample data & build DuckDB star schema + spatial geometry
python -m data.ingestion.download_tlc --mode sample
python -m data.ingestion.download_weather
python -m data.ingestion.generate_dimensions
python -m data.preprocessing.build_duckdb

# 3. Run linter and full automated test suite (89 tests)
ruff check .
pytest -v

# 4. Run FastAPI + Streamlit locally
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
python -m streamlit run frontend/app.py --server.port 8501

# 5. Launch full monitoring stack (API + UI + PostgreSQL + Prometheus + Grafana)
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up --build -d
# API Docs:   http://localhost:8000/docs
# Streamlit:  http://localhost:8501
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000
```

---

## 5. Repository Structure

```text
TransitIQ/
├── data/
│   ├── ingestion/       # NYC TLC Yellow/Green + HVFHV (PySpark/Polars) + NOAA Weather + GeoJSON
│   ├── quality/         # Polars schema normalization & 6-rule quarantine engine
│   ├── preprocessing/   # DuckDB star-schema, spatial geometry & federated HVFHV views
│   ├── schemas/         # catalog.yaml (12 tables), glossary.yaml, events.yaml, date_resolver
│   └── db.py            # Hardened read-only DuckDB connection manager
├── text_to_sql/
│   ├── retrieval/       # 3-corpus hybrid search (BM25 + dense cosine RRF + FK BFS)
│   ├── generation/      # Gemini, OpenAI, Ollama (local), Mock adapters + Query Guard
│   ├── validation/      # sqlglot AST security & schema allowlist validator
│   ├── correction/      # Structured DuckDB error parser, re-retrieval & plausibility checks
│   ├── conversation/    # Multi-turn follow-up query rewriter
│   ├── caching/         # Two-tier exact + entity-guarded semantic query cache
│   ├── explanation/     # Numerically grounded natural-language result explainer
│   └── visualization/   # Auto chart & geospatial choropleth/scatter selector
├── ml/
│   ├── forecasting/     # Causal features, Seasonal Naive, LightGBM, PyTorch N-HiTS MLP & backtests
│   └── anomaly_detection/ # Forecast Residual, STL Robust Z-Score, Isolation Forest & synthetic eval
├── evaluation/
│   ├── benchmark/       # v0 (220), v1 (590), v2 (1,018) & conversational (100) generators
│   ├── experiments/     # Committed JSON + Markdown ablation, ML, anomaly, multimodel & Spark reports
│   ├── runner.py        # Experiments A–E evaluation harness
│   ├── ablation.py      # Side-by-side ablation study runner
│   └── multimodel.py    # Experiment F multi-model Pareto evaluation runner
├── backend/
│   ├── api/             # FastAPI service (/query, /forecast, /anomalies, /history, /metrics)
│   ├── memory/          # Multi-turn conversation store
│   └── observability/   # SQLite & PostgreSQL trace stores + Prometheus metrics exporter
├── frontend/            # Streamlit multi-turn chat, Plotly choropleth, forecast & anomaly views
├── infrastructure/
│   ├── monitoring/      # Prometheus scrape config & Grafana overview dashboard JSON
│   └── aws/             # Terraform IaC (S3 lakehouse, ECR, ECS Fargate, Secrets Manager, Budgets)
├── tests/               # 89 automated tests across DQ, security, RAG, ML, anomaly, Spark & infra
├── Dockerfile
├── docker-compose.yml
├── docker-compose.monitoring.yml
└── .github/workflows/ci.yml
```

## 6. Example of the Working Product
<img width="1276" height="692" alt="image" src="https://github.com/user-attachments/assets/71dc3af6-1c3f-41af-8d38-e5da5e219134" />
