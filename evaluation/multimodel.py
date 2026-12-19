"""Experiment F — Multi-Model Pareto Evaluation Runner (§9, §12, §22.3 PRD).

Evaluates the best pipeline configuration (Experiment E) on the same benchmark split
(temperature = 0.0) across three distinct model classes:
  1. Hosted Low-Cost Model: gemini-3.1-flash-lite
  2. Hosted Frontier Model: gemini-3-flash-preview (or gpt-4o)
  3. Local Open-Weights Coder Model: qwen2.5-coder:7b via Ollama ($0.00 API cost)

Produces an Accuracy vs. Latency vs. Cost Pareto Comparison Matrix in
`evaluation/experiments/V3_MULTIMODEL_REPORT.md` and `v3_multimodel_report.json`.

Run via:
    python -m evaluation.multimodel --split dev --limit 30 --oracle
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evaluation.benchmark.schemas import SplitName
from evaluation.runner import (
    EXPERIMENTS_DIR,
    run_experiment,
)
from text_to_sql.config import (
    MODEL_PRICING_PER_1M_TOKENS,
    LLMProviderType,
    TextToSQLSettings,
)
from text_to_sql.pipeline import ExperimentMode


class ModelCandidate(BaseModel):
    """Specification of a model evaluated in Experiment F."""

    model_config = ConfigDict(protected_namespaces=())

    label: str
    model_class: Literal["hosted_low_cost", "hosted_frontier", "local_open_weights"]
    provider: LLMProviderType
    model: str
    temperature: float = 0.0


DEFAULT_CANDIDATES: tuple[ModelCandidate, ...] = (
    ModelCandidate(
        label="Hosted Low-Cost (Gemini 3.1 Flash Lite)",
        model_class="hosted_low_cost",
        provider="gemini",
        model="gemini-3.1-flash-lite",
    ),
    ModelCandidate(
        label="Hosted Frontier (Gemini 3 Flash Preview)",
        model_class="hosted_frontier",
        provider="gemini",
        model="gemini-3-flash-preview",
    ),
    ModelCandidate(
        label="Local Open-Weights (Qwen 2.5 Coder 7B / Ollama)",
        model_class="local_open_weights",
        provider="ollama",
        model="qwen2.5-coder:7b",
    ),
)


def compute_pareto_frontier(results: list[dict[str, Any]]) -> list[str]:
    """Return model names on the Pareto frontier for (max EX, min cost/1k, min p50 latency).

    A model B dominates model A if B is >= A on EX, <= A on cost_per_1k_usd,
    <= A on latency_p50_ms, and strictly better on at least one of those three objectives.
    """
    frontier: list[str] = []
    valid = [r for r in results if r.get("status") == "ok"]

    for a in valid:
        dominated = False
        for b in valid:
            if a["model"] == b["model"] and a["provider"] == b["provider"]:
                continue
            better_or_eq = (
                b["execution_accuracy_pct"] >= a["execution_accuracy_pct"]
                and b["cost_per_1k_queries_usd"] <= a["cost_per_1k_queries_usd"]
                and b["latency_p50_ms"] <= a["latency_p50_ms"]
            )
            strictly_better = (
                b["execution_accuracy_pct"] > a["execution_accuracy_pct"]
                or b["cost_per_1k_queries_usd"] < a["cost_per_1k_queries_usd"]
                or b["latency_p50_ms"] < a["latency_p50_ms"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(f"{a['provider']}/{a['model']}")
    return frontier


def _estimate_cost_per_1k(
    provider: str,
    model: str,
    avg_prompt_tokens: float,
    avg_completion_tokens: float,
) -> float:
    """Compute USD cost per 1,000 queries for a given model's token profile."""
    if provider in ("ollama", "mock"):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M_TOKENS.get(model, (0.15, 0.60))
    cost_per_q = (avg_prompt_tokens * in_rate + avg_completion_tokens * out_rate) / 1_000_000.0
    return round(cost_per_q * 1000.0, 4)


def run_multimodel_evaluation(
    *,
    candidates: list[ModelCandidate] | tuple[ModelCandidate, ...] = DEFAULT_CANDIDATES,
    experiment: ExperimentMode = "E",
    benchmark_version: str = "v1",
    split: SplitName = "dev",
    limit: int | None = 30,
    oracle: bool = False,
    db_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Experiment F across all candidate models and write Pareto comparison reports."""
    out_dir = output_dir or EXPERIMENTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_out_dir = out_dir / "multimodel_runs"
    sub_out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    for cand in candidates:
        cfg = TextToSQLSettings(
            llm_provider=cand.provider,
            llm_model=cand.model,
            llm_temperature=cand.temperature,
        )
        safe_model = cand.model.replace(":", "_").replace(".", "_")
        try:
            report = run_experiment(
                experiment=experiment,
                benchmark_version=benchmark_version,
                split=split,
                limit=limit,
                use_oracle=oracle,
                cfg=cfg,
                db_path=db_path,
                output_dir=sub_out_dir,
                output_stem=f"exp_f_{cand.provider}_{safe_model}",
            )
            m = report["metrics"]
            pd_diff = report["per_difficulty"]
            cost_1k = _estimate_cost_per_1k(
                cand.provider,
                cand.model,
                float(m["avg_prompt_tokens"]),
                float(m["avg_completion_tokens"]),
            )
            rows.append(
                {
                    "label": cand.label,
                    "model_class": cand.model_class,
                    "provider": cand.provider,
                    "model": cand.model,
                    "status": "ok",
                    "execution_accuracy_pct": float(m["execution_accuracy_pct"]),
                    "easy_ex_pct": float(pd_diff["easy"]["ex_pct"]),
                    "medium_ex_pct": float(pd_diff["medium"]["ex_pct"]),
                    "hard_ex_pct": float(pd_diff["hard"]["ex_pct"]),
                    "sql_validity_pct": float(m["sql_validity_pct"]),
                    "refusal_accuracy_pct": float(m["refusal_clarification_accuracy_pct"]),
                    "unsafe_sql_executed": int(m["unsafe_sql_executed"]),
                    "latency_p50_ms": float(m["latency_p50_ms"]),
                    "latency_p95_ms": float(m["latency_p95_ms"]),
                    "avg_prompt_tokens": float(m["avg_prompt_tokens"]),
                    "avg_completion_tokens": float(m["avg_completion_tokens"]),
                    "cost_per_1k_queries_usd": cost_1k,
                    "error": None,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "label": cand.label,
                    "model_class": cand.model_class,
                    "provider": cand.provider,
                    "model": cand.model,
                    "status": "skipped",
                    "execution_accuracy_pct": 0.0,
                    "easy_ex_pct": 0.0,
                    "medium_ex_pct": 0.0,
                    "hard_ex_pct": 0.0,
                    "sql_validity_pct": 0.0,
                    "refusal_accuracy_pct": 0.0,
                    "unsafe_sql_executed": 0,
                    "latency_p50_ms": 0.0,
                    "latency_p95_ms": 0.0,
                    "avg_prompt_tokens": 0.0,
                    "avg_completion_tokens": 0.0,
                    "cost_per_1k_queries_usd": 0.0,
                    "error": str(exc),
                }
            )

    pareto = compute_pareto_frontier(rows)
    payload: dict[str, Any] = {
        "experiment": f"Experiment F — Multi-Model Evaluation (Pipeline {experiment})",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "benchmark_version": benchmark_version,
        "split": split,
        "limit": limit,
        "oracle_mode": oracle,
        "pareto_frontier": pareto,
        "models": rows,
    }

    json_path = out_dir / "v3_multimodel_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        f"# Experiment F — Multi-Model Pareto Comparison Report (Pipeline {experiment})",
        "",
        f"- **Generated At (UTC):** `{payload['generated_at_utc']}`",
        f"- **Benchmark / Split:** `{benchmark_version}` / `{split}` (limit={limit})",
        f"- **Execution Mode:** `{'oracle_simulation' if oracle else 'live_llm'}`",
        f"- **Pareto-Optimal Models:** `{pareto}`",
        "",
        "## Accuracy vs. Latency vs. Cost Matrix (§12 & §22.3 PRD)",
        "",
        (
            "| Model Class | Provider / Model | EX (%) | Easy / Med / Hard (%) | "
            "SQL Valid (%) | Refusal (%) | p50 / p95 (ms) | Cost / 1K Queries (USD) | Pareto |"
        ),
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        key = f"{r['provider']}/{r['model']}"
        is_p = "✅" if key in pareto else "—"
        if r["status"] != "ok":
            md_lines.append(
                f"| `{r['model_class']}` | `{key}` | _skipped_ | — | — | — | — | — | — |"
            )
            continue
        md_lines.append(
            f"| `{r['model_class']}` | `{key}` | **{r['execution_accuracy_pct']:.1f}%** | "
            f"{r['easy_ex_pct']:.0f} / {r['medium_ex_pct']:.0f} / {r['hard_ex_pct']:.0f} | "
            f"{r['sql_validity_pct']:.1f}% | {r['refusal_accuracy_pct']:.1f}% | "
            f"{r['latency_p50_ms']:.1f} / {r['latency_p95_ms']:.1f} | "
            f"\\${r['cost_per_1k_queries_usd']:.4f} | {is_p} |"
        )

    md_lines.append("")
    md_path = out_dir / "V3_MULTIMODEL_REPORT.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment F multi-model evaluation.")
    parser.add_argument("--experiment", default="E", choices=["A", "B", "C", "D", "E"])
    parser.add_argument("--benchmark", default="v1", choices=["v0", "v1", "v2"])
    parser.add_argument("--split", default="dev", choices=["dev", "test", "few_shot"])
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()

    res = run_multimodel_evaluation(
        experiment=args.experiment,
        benchmark_version=args.benchmark,
        split=args.split,
        limit=args.limit,
        oracle=args.oracle,
    )
    print(
        f"Experiment F complete! Pareto frontier: {res['pareto_frontier']}. "
        "Report written to evaluation/experiments/V3_MULTIMODEL_REPORT.md"
    )


if __name__ == "__main__":
    main()
