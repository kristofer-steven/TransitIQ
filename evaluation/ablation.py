"""MVP Ablation Study runner comparing Experiments A, B, C, and D (§12 PRD)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evaluation.benchmark.schemas import SplitName
from evaluation.runner import (
    EXPERIMENTS_DIR,
    run_experiment,
)
from text_to_sql.pipeline import ExperimentMode

logger = logging.getLogger(__name__)

MVP_EXPERIMENTS: tuple[ExperimentMode, ...] = ("A", "B", "C", "D")


def render_ablation_markdown(summary: dict[str, Any]) -> str:
    """Render a side-by-side comparison Markdown table for Experiments A, B, C, and D."""
    lines: list[str] = [
        "# TransitIQ — MVP Ablation Study Report (Experiments A–D)",
        "",
        f"**Generated At (UTC):** `{summary['generated_at_utc']}`  ",
        f"**Benchmark Version:** `{summary['benchmark_version']}`  ",
        f"**Split:** `{summary['split']}`",
        "",
        "## 1. Headline Ablation Comparison (§12 PRD)",
        "",
        "| Exp | Configuration | EX (%) | Easy (%) | Med (%) | Hard (%) | "
        "Validity (%) | Recall (%) | Precision (%) | Refusal (%) | Unsafe | "
        "Avg Prompt Tok | Avg Cost ($) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]

    for exp_key in MVP_EXPERIMENTS:
        rep = summary["experiments"][exp_key]
        m = rep["metrics"]
        d = rep["per_difficulty"]
        lines.append(
            f"| **{exp_key}** | {rep['experiment']} | "
            f"**{m['execution_accuracy_pct']:.2f}** | "
            f"{d['easy']['ex_pct']:.2f} | "
            f"{d['medium']['ex_pct']:.2f} | "
            f"{d['hard']['ex_pct']:.2f} | "
            f"{m['sql_validity_pct']:.2f} | "
            f"{m['schema_linking_table_recall_pct']:.2f} | "
            f"{m['schema_linking_table_precision_pct']:.2f} | "
            f"{m['refusal_clarification_accuracy_pct']:.2f} | "
            f"{m['unsafe_sql_executed']} | "
            f"{m['avg_prompt_tokens']:.1f} | "
            f"${m['avg_cost_per_question_usd']:.6f} |"
        )

    lines.extend(["", "## 2. Failure Category Summary", ""])
    for exp_key in MVP_EXPERIMENTS:
        rep = summary["experiments"][exp_key]
        cats = rep["failure_categories"]
        cat_str = ", ".join(f"`{k}`={v}" for k, v in cats.items()) if cats else "None"
        lines.append(f"- **Experiment {exp_key}:** {cat_str}")

    lines.append("")
    return "\n".join(lines)


def run_mvp_ablation(
    split: SplitName = "dev",
    limit: int | None = None,
    use_oracle: bool = False,
    benchmark_version: str = "v1",
    output_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiments A, B, C, and D sequentially and save combined ablation reports."""
    target_dir = output_dir or EXPERIMENTS_DIR
    experiments_out: dict[str, dict[str, Any]] = {}
    for exp_mode in MVP_EXPERIMENTS:
        report = run_experiment(
            experiment=exp_mode,
            split=split,
            limit=limit,
            use_oracle=use_oracle,
            benchmark_version=benchmark_version,
            output_dir=target_dir,
            db_path=db_path,
        )
        experiments_out[exp_mode] = {
            "experiment": report["experiment"],
            "model": report["model"],
            "provider": report["provider"],
            "prompt_version": report["prompt_version"],
            "metrics": report["metrics"],
            "per_difficulty": report["per_difficulty"],
            "failure_categories": report["failure_categories"],
        }

    split_label = f"{split}_smoke_{limit}" if limit else split
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "benchmark_version": benchmark_version,
        "split": split_label,
        "experiments": experiments_out,
    }

    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "mvp_ablation_report.json"
    md_path = target_dir / "MVP_ABLATION_REPORT.md"

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_ablation_markdown(summary), encoding="utf-8")

    logger.info("[DONE] MVP Ablation Report saved to %s", md_path)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the MVP ablation study runner."""
    parser = argparse.ArgumentParser(
        description="Run MVP Ablation Study across Experiments A, B, C, and D."
    )
    parser.add_argument(
        "--benchmark",
        choices=("v0", "v1"),
        default="v1",
        help="Benchmark version (default: v1 ~600 questions).",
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
        help="Use deterministic Oracle adapter for offline verification.",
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
    run_mvp_ablation(
        split=args.split,
        limit=args.limit,
        use_oracle=args.oracle,
        benchmark_version=args.benchmark,
    )


if __name__ == "__main__":
    main()
