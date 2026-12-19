# Experiment E — Full RAG + Advanced Self-Correction (Re-Retrieval + Plausibility) — Evaluation Report

**Generated At (UTC):** `2026-12-19T10:59:02.324093+00:00`  
**Split:** `dev_smoke_30` (30 questions: 30 answerable, 0 unanswerable)  
**Provider / Model:** `mock` / `gemini-3-flash-preview` (temperature=0.0)  
**Prompt Version:** `v1_full_schema`

## 1. Headline Metrics (§11.2 PRD)

| Metric | Value | MVP Target |
| :--- | ---: | :--- |
| **Execution Accuracy (EX)** | **100.00%** | >= 80.0% |
| **SQL Validity** | **100.00%** | >= 97.0% |
| **Refusal / Clarification Accuracy** | **100.00%** | >= 90.0% |
| Schema-Linking Table Recall | 100.00% | >= 95.0% |
| Schema-Linking Table Precision | 75.00% | reported |
| Schema-Linking Column Recall | 100.00% | >= 95.0% |
| **Unsafe SQL Executed** | **0** | **0 (hard requirement)** |
| Exact Match (normalized SQL) | 100.00% | reported |
| Latency p50 / p95 (ms) | 23.02 / 25.98 | <= 4000 / <= 10000 |
| Avg Tokens (prompt / completion) | 2058.9 / 100.1 | reported |
| Avg Cost per Question (USD) | $0.000369 | <= $0.01 |

## 2. Execution Accuracy by Difficulty

| Difficulty | Answerable Questions | EX Hits | Execution Accuracy (%) | MVP Target |
| :--- | ---: | ---: | ---: | :--- |
| `easy` | 14 | 14 | **100.00%** | >= 90.0% |
| `medium` | 16 | 16 | **100.00%** | >= 80.0% |
| `hard` | 0 | 0 | **0.00%** | >= 60.0% |

## 3. Failure Category Breakdown

No evaluation failures recorded in this run.
