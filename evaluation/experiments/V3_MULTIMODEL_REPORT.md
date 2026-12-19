# Experiment F — Multi-Model Pareto Comparison Report (Pipeline E)

- **Generated At (UTC):** `2026-12-19T10:59:03.757057+00:00`
- **Benchmark / Split:** `v1` / `dev` (limit=30)
- **Execution Mode:** `oracle_simulation`
- **Pareto-Optimal Models:** `['ollama/qwen2.5-coder:7b']`

## Accuracy vs. Latency vs. Cost Matrix (§12 & §22.3 PRD)

| Model Class | Provider / Model | EX (%) | Easy / Med / Hard (%) | SQL Valid (%) | Refusal (%) | p50 / p95 (ms) | Cost / 1K Queries (USD) | Pareto |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hosted_low_cost` | `gemini/gemini-3.1-flash-lite` | **100.0%** | 100 / 100 / 0 | 100.0% | 100.0% | 24.7 / 27.1 | \$0.1844 | — |
| `hosted_frontier` | `gemini/gemini-3-flash-preview` | **100.0%** | 100 / 100 / 0 | 100.0% | 100.0% | 23.0 / 26.0 | \$0.3689 | — |
| `local_open_weights` | `ollama/qwen2.5-coder:7b` | **100.0%** | 100 / 100 / 0 | 100.0% | 100.0% | 23.0 / 25.5 | \$0.0000 | ✅ |
