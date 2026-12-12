# Experiment D — Full RAG + SQL Validation + Self-Correction — Evaluation Report

**Generated At (UTC):** `2026-12-12T10:43:43.440525+00:00`  
**Split:** `dev` (151 questions: 132 answerable, 19 unanswerable)  
**Provider / Model:** `mock` / `gemini-2.5-flash` (temperature=0.0)  
**Prompt Version:** `v1_full_schema`

## 1. Headline Metrics (§11.2 PRD)

| Metric | Value | MVP Target |
| :--- | ---: | :--- |
| **Execution Accuracy (EX)** | **100.00%** | >= 80.0% |
| **SQL Validity** | **100.00%** | >= 97.0% |
| **Refusal / Clarification Accuracy** | **100.00%** | >= 90.0% |
| Schema-Linking Table Recall | 95.45% | >= 95.0% |
| Schema-Linking Table Precision | 71.21% | reported |
| Schema-Linking Column Recall | 96.97% | >= 95.0% |
| **Unsafe SQL Executed** | **0** | **0 (hard requirement)** |
| Exact Match (normalized SQL) | 100.00% | reported |
| Latency p50 / p95 (ms) | 46.15 / 50.47 | <= 4000 / <= 10000 |
| Avg Tokens (prompt / completion) | 2090.4 / 104.3 | reported |
| Avg Cost per Question (USD) | $0.000376 | <= $0.01 |

## 2. Execution Accuracy by Difficulty

| Difficulty | Answerable Questions | EX Hits | Execution Accuracy (%) | MVP Target |
| :--- | ---: | ---: | ---: | :--- |
| `easy` | 27 | 27 | **100.00%** | >= 90.0% |
| `medium` | 87 | 87 | **100.00%** | >= 80.0% |
| `hard` | 18 | 18 | **100.00%** | >= 60.0% |

## 3. Failure Category Breakdown

No evaluation failures recorded in this run.
