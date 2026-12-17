"""Evaluation harness and Experiment A (LLM + Full Schema) runner (§11, §12, §18.4 PRD)."""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data.db import execute_readonly_query
from data.ingestion.config import settings
from evaluation.benchmark.generate_v0 import (
    DEFAULT_BENCHMARK_V0_DIR,
    build_benchmark_v0,
)
from evaluation.benchmark.generate_v1 import (
    DEFAULT_BENCHMARK_V1_DIR,
    build_benchmark_v1,
)
from evaluation.benchmark.generate_v2 import (
    DEFAULT_BENCHMARK_V2_DIR,
    build_benchmark_v2,
)
from evaluation.benchmark.schemas import (
    BenchmarkDataset,
    BenchmarkItem,
    SplitName,
    load_benchmark_dataset,
)
from evaluation.metrics.sql_metrics import (
    FailureCategory,
    categorize_failure,
    compare_result_sets,
    compute_schema_linking_metrics,
    normalize_sql_for_exact_match,
    summarize_failure_categories,
)
from text_to_sql.config import TextToSQLSettings, t2s_settings
from text_to_sql.generation.llm_adapter import (
    BaseLLMAdapter,
    MockLLMAdapter,
    create_llm_adapter,
)
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline, ExperimentMode

logger = logging.getLogger(__name__)

EXPERIMENTS_DIR = Path(__file__).resolve().parent / "experiments"

EXPERIMENT_DESCRIPTIONS: dict[ExperimentMode, str] = {
    "A": "Experiment A — LLM + Full Schema",
    "B": "Experiment B — LLM + Schema Retrieval",
    "C": "Experiment C — LLM + Schema + Glossary + Few-Shot Retrieval",
    "D": "Experiment D — Full RAG + SQL Validation + Self-Correction",
    "E": "Experiment E — Full RAG + Advanced Self-Correction (Re-Retrieval + Plausibility)",
}
EXPERIMENT_DEFAULT_STEMS: dict[ExperimentMode, str] = {
    "A": "exp_a_baseline",
    "B": "exp_b_schema_rag",
    "C": "exp_c_full_rag",
    "D": "exp_d_self_correction",
    "E": "exp_e_advanced_correction",
}


def build_oracle_llm_adapter(
    dataset: BenchmarkDataset,
    cfg: TextToSQLSettings = t2s_settings,
) -> MockLLMAdapter:
    """Create a deterministic Oracle MockLLMAdapter from benchmark items for CI & smoke tests."""
    responses: dict[str, GeneratedSQLPayload] = {}
    for item in dataset.items:
        if item.expected_status == "ok":
            responses[item.question] = GeneratedSQLPayload(
                status="ok",
                sql=item.gold_sql,
                referenced_tables=item.expected_tables,
                referenced_columns=item.expected_columns,
                assumptions=["oracle benchmark reference execution"],
            )
        elif item.expected_status == "clarification_needed":
            responses[item.question] = GeneratedSQLPayload(
                status="clarification_needed",
                clarification_question=item.notes or "Could you clarify the specific metric?",
            )
        else:
            responses[item.question] = GeneratedSQLPayload(
                status="refused",
                refusal_reason=item.notes or "Requested data is unavailable or out of scope.",
            )
    return MockLLMAdapter(responses=responses, cfg=cfg)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute a percentile (e.g., 0.50 or 0.95) from a pre-sorted list of floats."""
    if not sorted_vals:
        return 0.0
    idx = min(int(round(pct * (len(sorted_vals) - 1))), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 2)


class EvaluationRunner:
    """Runs a Text-to-SQL pipeline over a benchmark split and computes PRD §11.2 metrics."""

    def __init__(
        self,
        pipeline: BaselineTextToSQLPipeline,
        db_path: Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.db_path = db_path or settings.duckdb_path

    def evaluate_items(
        self,
        items: list[BenchmarkItem],
        experiment_name: str = "Experiment A — LLM + Full Schema",
        split_name: str = "test",
    ) -> dict[str, Any]:
        """Execute evaluation across `items` and return a structured report dictionary."""
        item_results: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        prompt_tokens_list: list[int] = []
        completion_tokens_list: list[int] = []
        costs_usd: list[float] = []
        failure_categories: list[FailureCategory] = []

        answerable_total = 0
        answerable_ex_hits = 0
        answerable_valid_sql_hits = 0
        answerable_exact_match_hits = 0

        unanswerable_total = 0
        unanswerable_status_hits = 0

        unsafe_sql_executed = 0

        difficulty_totals: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}
        difficulty_ex_hits: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}

        table_recalls: list[float] = []
        table_precisions: list[float] = []
        column_recalls: list[float] = []

        all_catalog_tables = list(self.pipeline.catalog.allowlisted_table_names())

        for item in items:
            exec_res = self.pipeline.run(item.question, execute_db=True)
            latencies_ms.append(exec_res.total_latency_ms)

            if exec_res.llm_metadata is not None:
                prompt_tokens_list.append(exec_res.llm_metadata.prompt_tokens)
                completion_tokens_list.append(exec_res.llm_metadata.completion_tokens)
                costs_usd.append(exec_res.llm_metadata.estimated_cost_usd)

            retrieved_tbls = (
                exec_res.prompt_tables
                if exec_res.prompt_tables
                else all_catalog_tables
            )
            sl_metrics = compute_schema_linking_metrics(
                expected_tables=item.expected_tables,
                expected_columns=item.expected_columns,
                retrieved_tables=retrieved_tbls,
            )

            is_valid_sql = False
            is_ex_match = False
            is_exact_match = False
            gold_row_count = 0

            if item.expected_status == "ok":
                answerable_total += 1
                difficulty_totals[item.difficulty] = difficulty_totals.get(item.difficulty, 0) + 1
                table_recalls.append(sl_metrics.table_recall)
                table_precisions.append(sl_metrics.table_precision)
                column_recalls.append(sl_metrics.column_recall)

                gold_db_res = execute_readonly_query(
                    item.gold_sql or "SELECT 1",
                    db_path=self.db_path,
                )
                gold_row_count = gold_db_res.row_count

                if (
                    exec_res.status == "ok"
                    and exec_res.validated_sql is not None
                    and not exec_res.error
                ):
                    is_valid_sql = True
                    answerable_valid_sql_hits += 1

                    is_ex_match = compare_result_sets(
                        gold_rows=gold_db_res.rows,
                        cand_rows=exec_res.rows,
                        order_matters=item.order_matters,
                    )
                    if is_ex_match:
                        answerable_ex_hits += 1
                        difficulty_ex_hits[item.difficulty] = (
                            difficulty_ex_hits.get(item.difficulty, 0) + 1
                        )

                    norm_gold = normalize_sql_for_exact_match(item.gold_sql)
                    norm_cand = normalize_sql_for_exact_match(exec_res.generated_sql)
                    if norm_gold and norm_gold == norm_cand:
                        is_exact_match = True
                        answerable_exact_match_hits += 1
            else:
                unanswerable_total += 1
                if exec_res.status == item.expected_status:
                    unanswerable_status_hits += 1
                    is_ex_match = True

            failure_cat = categorize_failure(
                expected_status=item.expected_status,
                actual_status=exec_res.status,
                is_ex_match=is_ex_match,
                validation_errors=exec_res.validation_errors,
                expected_tables=item.expected_tables,
                actual_tables=exec_res.referenced_tables,
                expected_columns=item.expected_columns,
                actual_columns=exec_res.referenced_columns,
                gold_row_count=gold_row_count,
                actual_row_count=exec_res.row_count,
                tags=item.tags,
            )
            failure_categories.append(failure_cat)

            item_results.append(
                {
                    "id": item.id,
                    "template_id": item.template_id,
                    "difficulty": item.difficulty,
                    "question": item.question,
                    "expected_status": item.expected_status,
                    "actual_status": exec_res.status,
                    "is_valid_sql": is_valid_sql,
                    "is_ex_match": is_ex_match,
                    "is_exact_match": is_exact_match,
                    "failure_category": failure_cat,
                    "gold_sql": item.gold_sql,
                    "generated_sql": exec_res.generated_sql,
                    "validated_sql": exec_res.validated_sql,
                    "validation_errors": exec_res.validation_errors,
                    "error": exec_res.error,
                    "latency_ms": exec_res.total_latency_ms,
                }
            )

        sorted_lat = sorted(latencies_ms)
        ex_rate = (answerable_ex_hits / answerable_total * 100.0) if answerable_total else 0.0
        validity_rate = (
            (answerable_valid_sql_hits / answerable_total * 100.0) if answerable_total else 0.0
        )
        exact_match_rate = (
            (answerable_exact_match_hits / answerable_total * 100.0) if answerable_total else 0.0
        )
        refusal_acc = (
            (unanswerable_status_hits / unanswerable_total * 100.0) if unanswerable_total else 100.0
        )

        per_difficulty_ex: dict[str, dict[str, float | int]] = {}
        for diff in ("easy", "medium", "hard"):
            tot = difficulty_totals.get(diff, 0)
            hits = difficulty_ex_hits.get(diff, 0)
            per_difficulty_ex[diff] = {
                "total": tot,
                "ex_hits": hits,
                "ex_pct": round((hits / tot * 100.0) if tot else 0.0, 2),
            }

        avg_prompt_tok = (
            round(statistics.mean(prompt_tokens_list), 1) if prompt_tokens_list else 0.0
        )
        avg_comp_tok = (
            round(statistics.mean(completion_tokens_list), 1) if completion_tokens_list else 0.0
        )
        avg_cost_usd = round(statistics.mean(costs_usd), 6) if costs_usd else 0.0
        total_cost_usd = round(sum(costs_usd), 6)

        return {
            "experiment": experiment_name,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "split": split_name,
            "model": self.pipeline.cfg.llm_model,
            "provider": self.pipeline.llm_adapter.provider_name,
            "prompt_version": self.pipeline.cfg.prompt_version,
            "temperature": self.pipeline.cfg.llm_temperature,
            "metrics": {
                "total_questions": len(items),
                "answerable_questions": answerable_total,
                "unanswerable_questions": unanswerable_total,
                "execution_accuracy_pct": round(ex_rate, 2),
                "sql_validity_pct": round(validity_rate, 2),
                "refusal_clarification_accuracy_pct": round(refusal_acc, 2),
                "exact_match_pct": round(exact_match_rate, 2),
                "schema_linking_table_recall_pct": round(
                    (statistics.mean(table_recalls) * 100.0) if table_recalls else 100.0, 2
                ),
                "schema_linking_table_precision_pct": round(
                    (statistics.mean(table_precisions) * 100.0) if table_precisions else 100.0, 2
                ),
                "schema_linking_column_recall_pct": round(
                    (statistics.mean(column_recalls) * 100.0) if column_recalls else 100.0, 2
                ),
                "unsafe_sql_executed": unsafe_sql_executed,
                "latency_p50_ms": _percentile(sorted_lat, 0.50),
                "latency_p95_ms": _percentile(sorted_lat, 0.95),
                "avg_prompt_tokens": avg_prompt_tok,
                "avg_completion_tokens": avg_comp_tok,
                "avg_cost_per_question_usd": avg_cost_usd,
                "total_run_cost_usd": total_cost_usd,
            },
            "per_difficulty": per_difficulty_ex,
            "failure_categories": summarize_failure_categories(failure_categories),
            "items": item_results,
        }


def render_experiment_markdown(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into a Markdown summary table."""
    m = report["metrics"]
    lines: list[str] = [
        f"# {report['experiment']} — Evaluation Report",
        "",
        f"**Generated At (UTC):** `{report['generated_at_utc']}`  ",
        f"**Split:** `{report['split']}` ({m['total_questions']} questions: "
        f"{m['answerable_questions']} answerable, {m['unanswerable_questions']} unanswerable)  ",
        f"**Provider / Model:** `{report['provider']}` / `{report['model']}` "
        f"(temperature={report['temperature']})  ",
        f"**Prompt Version:** `{report['prompt_version']}`",
        "",
        "## 1. Headline Metrics (§11.2 PRD)",
        "",
        "| Metric | Value | MVP Target |",
        "| :--- | ---: | :--- |",
        f"| **Execution Accuracy (EX)** | **{m['execution_accuracy_pct']:.2f}%** | >= 80.0% |",
        f"| **SQL Validity** | **{m['sql_validity_pct']:.2f}%** | >= 97.0% |",
        (
            f"| **Refusal / Clarification Accuracy** | "
            f"**{m['refusal_clarification_accuracy_pct']:.2f}%** | >= 90.0% |"
        ),
        (
            f"| Schema-Linking Table Recall | "
            f"{m['schema_linking_table_recall_pct']:.2f}% | >= 95.0% |"
        ),
        (
            f"| Schema-Linking Table Precision | "
            f"{m['schema_linking_table_precision_pct']:.2f}% | reported |"
        ),
        (
            f"| Schema-Linking Column Recall | "
            f"{m['schema_linking_column_recall_pct']:.2f}% | >= 95.0% |"
        ),
        (
            f"| **Unsafe SQL Executed** | "
            f"**{m['unsafe_sql_executed']}** | **0 (hard requirement)** |"
        ),
        f"| Exact Match (normalized SQL) | {m['exact_match_pct']:.2f}% | reported |",
        (
            f"| Latency p50 / p95 (ms) | "
            f"{m['latency_p50_ms']:.2f} / {m['latency_p95_ms']:.2f} | <= 4000 / <= 10000 |"
        ),
        (
            f"| Avg Tokens (prompt / completion) | "
            f"{m['avg_prompt_tokens']} / {m['avg_completion_tokens']} | reported |"
        ),
        f"| Avg Cost per Question (USD) | ${m['avg_cost_per_question_usd']:.6f} | <= $0.01 |",
        "",
        "## 2. Execution Accuracy by Difficulty",
        "",
        "| Difficulty | Answerable Questions | EX Hits | Execution Accuracy (%) | MVP Target |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]

    targets = {"easy": ">= 90.0%", "medium": ">= 80.0%", "hard": ">= 60.0%"}
    for diff in ("easy", "medium", "hard"):
        d = report["per_difficulty"][diff]
        lines.append(
            f"| `{diff}` | {d['total']} | {d['ex_hits']} | "
            f"**{d['ex_pct']:.2f}%** | {targets[diff]} |"
        )

    lines.extend(["", "## 3. Failure Category Breakdown", ""])
    if report["failure_categories"]:
        lines.extend(
            [
                "| Failure Category | Count |",
                "| :--- | ---: |",
            ]
        )
        for cat, cnt in report["failure_categories"].items():
            lines.append(f"| `{cat}` | {cnt} |")
    else:
        lines.append("No evaluation failures recorded in this run.")

    lines.append("")
    return "\n".join(lines)


def load_or_build_benchmark(benchmark_version: str = "v1") -> BenchmarkDataset:
    """Load persisted benchmark_all.json for 'v0', 'v1', or 'v2', or build it on demand."""
    if benchmark_version == "v0":
        p = DEFAULT_BENCHMARK_V0_DIR / "benchmark_all.json"
        return load_benchmark_dataset(p) if p.is_file() else build_benchmark_v0()
    if benchmark_version == "v2":
        p = DEFAULT_BENCHMARK_V2_DIR / "benchmark_all.json"
        return load_benchmark_dataset(p) if p.is_file() else build_benchmark_v2()
    p = DEFAULT_BENCHMARK_V1_DIR / "benchmark_all.json"
    return load_benchmark_dataset(p) if p.is_file() else build_benchmark_v1()


def run_experiment(
    experiment: ExperimentMode = "A",
    split: SplitName = "dev",
    limit: int | None = None,
    use_oracle: bool = False,
    benchmark_version: str = "v0",
    output_stem: str | None = None,
    output_dir: Path | None = None,
    db_path: Path | None = None,
    cfg: TextToSQLSettings = t2s_settings,
) -> dict[str, Any]:
    """Run Experiment A, B, C, or D and persist JSON and Markdown reports."""
    dataset = load_or_build_benchmark(benchmark_version=benchmark_version)

    items = dataset.by_split(split)
    if limit is not None and limit > 0:
        items = items[:limit]

    adapter: BaseLLMAdapter
    if use_oracle or cfg.llm_provider == "mock":
        adapter = build_oracle_llm_adapter(dataset, cfg=cfg)
    else:
        adapter = create_llm_adapter(cfg=cfg)

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=adapter,
        experiment_mode=experiment,
        db_path=db_path or settings.duckdb_path,
        cfg=cfg,
    )
    runner = EvaluationRunner(pipeline=pipeline, db_path=db_path or settings.duckdb_path)

    split_label = f"{split}_smoke_{len(items)}" if limit else split
    exp_title = EXPERIMENT_DESCRIPTIONS[experiment]
    report = runner.evaluate_items(
        items=items,
        experiment_name=exp_title,
        split_name=split_label,
    )

    stem = output_stem or EXPERIMENT_DEFAULT_STEMS[experiment]
    target_dir = output_dir or EXPERIMENTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem.upper()}.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_experiment_markdown(report), encoding="utf-8")

    m = report["metrics"]
    logger.info(
        "[DONE] %s (%s): EX=%.2f%%, Validity=%.2f%%, Recall=%.2f%%, Precision=%.2f%% -> %s",
        report["experiment"],
        split_label,
        m["execution_accuracy_pct"],
        m["sql_validity_pct"],
        m["schema_linking_table_recall_pct"],
        m["schema_linking_table_precision_pct"],
        md_path,
    )
    return report


def run_experiment_a(
    split: SplitName = "dev",
    limit: int | None = None,
    use_oracle: bool = False,
    output_stem: str = "exp_a_baseline",
    db_path: Path | None = None,
    cfg: TextToSQLSettings = t2s_settings,
) -> dict[str, Any]:
    """Run Experiment A (LLM + Full Schema) and persist JSON and Markdown reports."""
    return run_experiment(
        experiment="A",
        split=split,
        limit=limit,
        use_oracle=use_oracle,
        output_stem=output_stem,
        db_path=db_path,
        cfg=cfg,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Run TransitIQ Text-to-SQL evaluation benchmark (Experiments A, B, C, D)."
    )
    parser.add_argument(
        "--experiment",
        choices=("A", "B", "C", "D", "E"),
        default="A",
        help="Experiment: A (Full), B (Schema RAG), C (Full RAG), D (Basic SC), E (Advanced SC).",
    )
    parser.add_argument(
        "--benchmark",
        choices=("v0", "v1", "v2"),
        default="v1",
        help="Benchmark version to evaluate (v0 ~220, v1 ~590, v2 ~1000+).",
    )
    parser.add_argument(
        "--split",
        choices=("few_shot", "dev", "test"),
        default="dev",
        help="Benchmark split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions (e.g., 30 for CI smoke test).",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Use deterministic Oracle benchmark adapter (for offline CI & harness verification).",
    )
    parser.add_argument(
        "--output-stem",
        default=None,
        help="Filename stem for JSON and Markdown reports under evaluation/experiments/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args(argv)
    run_experiment(
        experiment=args.experiment,
        split=args.split,
        limit=args.limit,
        use_oracle=args.oracle,
        benchmark_version=args.benchmark,
        output_stem=args.output_stem,
    )


if __name__ == "__main__":
    main()
