# TransitIQ — MVP Ablation Study Report (Experiments A–D)

**Generated At (UTC):** `2026-12-12T10:43:43.447047+00:00`  
**Benchmark Version:** `v1`  
**Split:** `dev`

## 1. Headline Ablation Comparison (§12 PRD)

| Exp | Configuration | EX (%) | Easy (%) | Med (%) | Hard (%) | Validity (%) | Recall (%) | Precision (%) | Refusal (%) | Unsafe | Avg Prompt Tok | Avg Cost ($) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | Experiment A — LLM + Full Schema | **100.00** | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 18.85 | 100.00 | 0 | 4229.3 | $0.000693 |
| **B** | Experiment B — LLM + Schema Retrieval | **100.00** | 100.00 | 100.00 | 100.00 | 100.00 | 95.45 | 71.46 | 100.00 | 0 | 1838.3 | $0.000334 |
| **C** | Experiment C — LLM + Schema + Glossary + Few-Shot Retrieval | **100.00** | 100.00 | 100.00 | 100.00 | 100.00 | 95.45 | 71.21 | 100.00 | 0 | 2074.9 | $0.000370 |
| **D** | Experiment D — Full RAG + SQL Validation + Self-Correction | **100.00** | 100.00 | 100.00 | 100.00 | 100.00 | 95.45 | 71.21 | 100.00 | 0 | 2090.4 | $0.000376 |

## 2. Failure Category Summary

- **Experiment A:** None
- **Experiment B:** None
- **Experiment C:** None
- **Experiment D:** None
