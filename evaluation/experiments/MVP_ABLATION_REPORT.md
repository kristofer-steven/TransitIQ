# TransitIQ — MVP Ablation Study Report (Experiments A–D)

**Generated At (UTC):** `2026-12-12T10:14:39.764011+00:00`  
**Benchmark Version:** `v1`  
**Split:** `dev_smoke_10`

## 1. Headline Ablation Comparison (§12 PRD)

| Exp | Configuration | EX (%) | Easy (%) | Med (%) | Hard (%) | Validity (%) | Recall (%) | Precision (%) | Refusal (%) | Unsafe | Avg Prompt Tok | Avg Cost ($) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Experiment A — LLM + Full Schema | **100.00** | 100.00 | 0.00 | 0.00 | 100.00 | 100.00 | 11.11 | 100.00 | 0 | 4227.5 | $0.000678 |
| **B** | Experiment B — LLM + Schema Retrieval | **100.00** | 100.00 | 0.00 | 0.00 | 100.00 | 100.00 | 68.33 | 100.00 | 0 | 1728.6 | $0.000303 |
| **C** | Experiment C — LLM + Schema + Glossary + Few-Shot Retrieval | **100.00** | 100.00 | 0.00 | 0.00 | 100.00 | 100.00 | 68.33 | 100.00 | 0 | 1930.7 | $0.000333 |
| **D** | Experiment D — Full RAG + SQL Validation + Self-Correction | **100.00** | 100.00 | 0.00 | 0.00 | 100.00 | 100.00 | 68.33 | 100.00 | 0 | 1930.7 | $0.000333 |

## 2. Failure Category Summary

- **Experiment A:** None
- **Experiment B:** None
- **Experiment C:** None
- **Experiment D:** None
