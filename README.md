# TransitIQ — Natural Language Urban Mobility Intelligence Platform

**TransitIQ** is an end-to-end AI/ML engineering platform that enables analysts to query large-scale NYC urban mobility datasets (~81.5M Yellow & Green Taxi trips + NOAA Central Park weather + US holiday calendars) in natural language and receive **validated DuckDB SQL, grounded explanations, automatic visualizations, and reproducible evaluation benchmarks**.

---

## 1. Problem & Motivation

Large-scale transportation datasets hold rich operational insights (zone demand, peak hours, travel duration, fares, tipping behavior, weather impacts), but extracting them typically requires deep knowledge of database schemas, SQL dialect quirks, and domain definitions (e.g., cash tips are unrecorded in NYC TLC data, so average tips must filter to credit-card trips).

TransitIQ removes this friction while prioritizing **query correctness, zero unsafe SQL executions, explainability, and measurable AI evaluation**.

---

## 2. System & AI Architecture

```mermaid
flowchart TD
    User["User (Streamlit UI / REST API)"] --> Guard["Query Understanding & Guard (F-013)"]
    Guard -->|"Ambiguous / Out-of-Scope"| Clarify["Clarification or Polite Refusal"]
    Guard -->|"Answerable"| RAG["Hybrid Context Retriever (BM25 + Dense Cosine RRF)"]
    RAG -->|"Pruned Schema + FK Joins + Glossary + Few-Shot"| LLM["Provider-Agnostic LLM Adapter (Structured JSON)"]
    LLM --> Validator["sqlglot AST SQL Validator (DuckDB Dialect)"]
    Validator -->|"Invalid (<= 2 Retries)"| Corrector["SQL Self-Correction Loop (F-005)"]
    Corrector --> LLM
    Validator -->|"Valid & LIMIT Clamped"| DuckDB["DuckDB Analytical Star Schema (Read-Only)"]
    DuckDB --> Analyzer["Grounded Explainer (F-006) + Auto-Chart Selector (F-007)"]
    Analyzer --> Traces["SQLite Observability Trace Store (§17)"]
    Analyzer --> User
```

### Polyglot Persistence Strategy
* **DuckDB (Columnar OLAP — Read-Only):** Analytical star schema (`fact_trips`, `agg_zone_hourly_demand`, dimensions, `weather_daily`, `trips_quarantine`) optimized for multi-threaded vectorized aggregations over tens of millions of rows on a single laptop.
* **SQLite (OLTP App State):** Per-request observability traces (`request_id`, retrieved context IDs, SQL attempts, latency, tokens, estimated USD cost).
* **In-Process NumPy + BM25 Index:** Sub-millisecond hybrid retrieval over `< 5,000` schema, glossary, and few-shot documents without external vector DB overhead.

---

## 3. Dataset & Data Quality Reconciliation

* **Primary Data:** NYC TLC Trip Record Data (Yellow & Green Taxi Parquet, `2023-01` to `2024-12`, ~81.5M raw rows).
* **Supplementary Data:** NYC TLC Taxi Zone Lookup (265 zones), NOAA GHCN-Daily Central Park Weather (`USW00094728`, 731 days), and US Federal Holiday Calendar (`dim_date`).
* **Strict Quarantine Invariant:** Every ingested monthly file enforces exact reconciliation:
  $$\text{Raw Rows} = \text{Clean Rows (\texttt{fact\_trips})} + \text{Quarantined Rows (\texttt{trips\_quarantine})}$$
* **Data Quality Rules:** Invalid/inverted timestamps, out-of-month pickups, duration `> 24h`, distance `<= 0` or `> 200 mi`, negative fare/total amounts, and exact duplicates are routed to `trips_quarantine` with `rejection_reason`.

---

## 4. Hybrid RAG, Security Guardrails & Self-Correction

1. **Three-Corpus Hybrid Retrieval (`text_to_sql/retrieval/`):**
   * Indexes **Schema (`catalog.yaml`)**, **Semantic Business Glossary (`glossary.yaml`)**, and **Few-Shot SQL Examples** (strictly isolated to the `few_shot` split with automated zero-leakage assertions).
   * Merges **Okapi BM25** and **L2-normalized Dense Cosine Similarity** via **Reciprocal Rank Fusion (RRF)** and automatically completes **Foreign-Key join paths** via BFS.
2. **AST-Based SQL Security Validator (`text_to_sql/validation/sql_validator.py`):**
   * Uses `sqlglot` (DuckDB dialect) — never regex — to enforce a single `SELECT` / `WITH ... SELECT` statement, allowlisted tables/columns from `catalog.yaml`, zero DDL/DML/Admin statements, zero file/network functions (`read_parquet`, `read_csv`, `httpfs`), no `CROSS JOIN`, and automatic `LIMIT 1000` clamping.
   * Combined with DuckDB `read_only=True`, `enable_external_access=false`, and a 30s execution timeout interrupt (`data/db.py`).
   * Verified against a **23-payload adversarial security test suite** with **0 unsafe executions**.
3. **Self-Correction & Query Guard (`text_to_sql/correction/` & `query_guard.py`):**
   * Feeds validator or DuckDB error messages back to the LLM (up to 2 retry attempts).
   * Refuses out-of-range years (`< 2023` or `> 2024`), destructive intents, PII/missing data (drivers, GPS lat/lon, subway/FHV), and asks for clarification on underspecified terms.

---

## 5. Evaluation Methodology & MVP Ablation Results

* **Benchmark v1 (`evaluation/benchmark/v1/`):** **590 questions** (530 answerable + 60 unanswerable/ambiguous) across 65 SQL templates, **split strictly by `template_id`** (`147 few_shot`, `151 dev`, `292 test`) to guarantee zero template leakage.
* **Result Comparison (EX):** Multiset row comparison (ordered when `order_matters=True` with tie resolution), column-position projection, and `1e-4` relative float tolerance.

### MVP Ablation Harness Verification (`dev` split, 151 questions — Prompt & RAG Efficiency)

| Exp | Configuration | Schema Recall (%) | Table Precision (%) | Unsafe SQL | Avg Prompt Tokens | Est. Cost / Query |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **A** | LLM + Full Schema | 100.00% | 18.85% | **0** | 4,229.3 | \$0.000693 |
| **B** | LLM + Schema Retrieval | 95.45% | **71.46%** | **0** | **1,838.3** | \$0.000334 |
| **C** | LLM + Schema + Glossary + Few-Shot | 95.45% | 71.21% | **0** | 2,074.9 | \$0.000370 |
| **D** | Full RAG + Validation + Self-Correction | 95.45% | 71.21% | **0** | 2,090.4 | \$0.000376 |

> **Running Live LLM Evaluation:** Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` and run `make eval-ablation` (`python -m evaluation.ablation --benchmark v1 --split test`) to populate `evaluation/experiments/MVP_ABLATION_REPORT.md` with live hosted LLM Execution Accuracy across all 292 held-out Test questions.

---

## 6. Quickstart (Reproducible from Public Data)

```bash
# 1. Setup environment and install dependencies
cp .env.example .env
make setup

# 2. Download sample data (1 month, ~50 MB) or full dataset (24 months, ~81.5M rows)
make download-sample
# make download-full

# 3. Verify raw Parquet manifest & build DuckDB star schema + DQ report
make verify-raw
make ingest

# 4. Run linter and full automated test suite
make lint
make test

# 5. Launch FastAPI backend + Streamlit UI via Docker Compose
make up
# API Docs: http://localhost:8000/docs
# Streamlit UI: http://localhost:8501
```

---

## 7. Repository Structure

```text
TransitIQ/
├── data/
│   ├── ingestion/       # Idempotent NYC TLC, NOAA weather, and dimension loaders
│   ├── quality/         # Polars schema normalization & 6-rule quarantine engine
│   ├── preprocessing/   # DuckDB star-schema builder & DQ reconciliation report
│   ├── schemas/         # catalog.yaml, glossary.yaml, Pydantic loader, date_resolver
│   └── db.py            # Hardened read-only DuckDB connection manager
├── text_to_sql/
│   ├── retrieval/       # Three-corpus hybrid search (BM25 + dense cosine RRF + FK graph)
│   ├── generation/      # Provider-agnostic LLM adapter, prompt builder, query guard
│   ├── validation/      # sqlglot AST security & schema allowlist validator
│   ├── correction/      # Basic SQL self-correction loop (<= 2 retries)
│   ├── explanation/     # Numerically grounded natural-language result explainer
│   ├── visualization/   # Automatic chart selector (metric, line, bar, histogram)
│   ├── prompts/         # Versioned prompt templates (v1_full_schema, v2_rag_context, v1_self_correction)
│   └── pipeline.py      # End-to-end Experiments A–D execution pipeline
├── evaluation/
│   ├── benchmark/       # Benchmark v0 (220 q) & v1 (590 q) template-split generators
│   ├── metrics/         # Multiset EX comparator, schema-linking & failure categorizer
│   ├── experiments/     # Committed JSON + Markdown evaluation & ablation reports
│   ├── runner.py        # Experiment A–D evaluation harness
│   └── ablation.py      # Side-by-side MVP ablation study runner
├── backend/
│   ├── api/             # FastAPI REST endpoints (/query, /health, /traces) & rate limiter
│   └── observability/   # SQLite trace store (§17)
├── frontend/            # Streamlit UI & Plotly interactive chart renderer
├── tests/               # Unit, DQ, adversarial security, retrieval, API, and UI tests
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

---

## 8. Limitations & Roadmap (V2 / V3)

* **Current MVP Limitations:** Historical NYC Yellow & Green Taxi data (`2023–2024`) only; zone-level geography (no point lat/lon); single-turn queries without conversational memory.
* **V2 Roadmap:** Multi-turn conversational context & query history, advanced self-correction with targeted re-retrieval, zone-level choropleth maps (`DuckDB spatial`), and hourly zone demand forecasting (`LightGBM` vs. seasonal naive baseline).
* **V3 Roadmap:** Urban mobility anomaly detection (forecast residuals, STL + robust z-score, Isolation Forest), multi-model comparison (hosted + local Ollama coder models), PySpark distributed ETL for 400M+ HVFHV (Uber/Lyft) records, and AWS ECS Fargate + Prometheus/Grafana deployment.
