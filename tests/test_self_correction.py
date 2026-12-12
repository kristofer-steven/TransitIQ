"""Unit tests for Week 6 Clarification/Refusal Guard, SQL Self-Correction, and Benchmark v1."""

from __future__ import annotations

from pathlib import Path

from data.preprocessing.build_duckdb import build_star_schema
from evaluation.ablation import run_mvp_ablation
from evaluation.benchmark.generate_v1 import build_benchmark_v1
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.generation.query_guard import evaluate_query_guard
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline


def test_benchmark_v1_size_splits_and_zero_leakage() -> None:
    """Verify Benchmark v1 reaches ~600 questions with zero template leakage across splits."""
    dataset = build_benchmark_v1()
    assert len(dataset.items) >= 590
    assert dataset.verify_no_template_leakage() == []

    few_shot = dataset.by_split("few_shot")
    dev = dataset.by_split("dev")
    test = dataset.by_split("test")
    assert len(few_shot) >= 140
    assert len(dev) >= 140
    assert len(test) >= 290

    unanswerable = [item for item in dataset.items if item.expected_status != "ok"]
    assert len(unanswerable) == 60


def test_query_guard_accuracy_exceeds_90_percent_on_benchmark_v1() -> None:
    """Verify QueryGuard achieves >= 90% accuracy on unanswerable items and 0% false refusals."""
    dataset = build_benchmark_v1()

    unanswerable_items = [item for item in dataset.items if item.expected_status != "ok"]
    correct_unanswerable = 0
    for item in unanswerable_items:
        res = evaluate_query_guard(item.question)
        if res.status == item.expected_status:
            correct_unanswerable += 1

    unanswerable_acc = correct_unanswerable / len(unanswerable_items)
    assert unanswerable_acc >= 0.90, f"Refusal/Clarification accuracy {unanswerable_acc:.2%} < 90%"

    # Ensure zero false refusals or false clarifications on answerable questions
    answerable_items = [item for item in dataset.items if item.expected_status == "ok"]
    false_blocks = [
        (item.id, item.question, evaluate_query_guard(item.question))
        for item in answerable_items
        if evaluate_query_guard(item.question).status != "pass"
    ]
    assert false_blocks == [], f"False refusals on answerable questions: {false_blocks[:5]}"


def test_self_correction_recovers_from_hallucinated_column(tmp_path: Path) -> None:
    """Verify Experiment D recovers on attempt 2 when attempt 1 hallucinates a column name."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    call_count = 0

    def _flaky_handler(_question: str) -> GeneratedSQLPayload:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First attempt hallucinates 'pickup_area' (PRD §6 F-005 example)
            return GeneratedSQLPayload(
                status="ok",
                sql="SELECT pickup_area, COUNT(*) AS trips FROM fact_trips GROUP BY pickup_area",
                referenced_tables=["fact_trips"],
            )
        # Second attempt fixes the query after receiving validator error feedback
        return GeneratedSQLPayload(
            status="ok",
            sql=(
                "SELECT z.zone, COUNT(*) AS trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "GROUP BY z.zone "
                "ORDER BY trips DESC"
            ),
            referenced_tables=["fact_trips", "dim_zone"],
            assumptions=["corrected hallucinated column pickup_area -> dim_zone.zone"],
        )

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=MockLLMAdapter(handler=_flaky_handler),
        experiment_mode="D",
        db_path=cfg.duckdb_path,
    )

    res = pipeline.run("Which zones have the highest pickup demand?")
    assert res.status == "ok"
    assert res.correction_attempts == 1
    assert len(res.sql_attempts) == 2
    assert res.sql_attempts[0].succeeded is False
    assert res.sql_attempts[1].succeeded is True
    assert res.row_count == 2


def test_self_correction_respects_max_2_retries(tmp_path: Path) -> None:
    """Verify Experiment D stops cleanly after max 2 correction attempts if SQL stays invalid."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    def _always_broken(_question: str) -> GeneratedSQLPayload:
        return GeneratedSQLPayload(
            status="ok",
            sql="SELECT fake_column FROM fact_trips",
            referenced_tables=["fact_trips"],
        )

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=MockLLMAdapter(handler=_always_broken),
        experiment_mode="D",
        max_correction_attempts=2,
        db_path=cfg.duckdb_path,
    )

    res = pipeline.run("Count trips by fake column")
    assert res.status == "error"
    assert res.correction_attempts == 2
    assert len(res.sql_attempts) == 3  # 1 initial attempt + 2 correction retries


def test_mvp_ablation_runner_smoke(tmp_path: Path) -> None:
    """Verify MVP Ablation Study (Experiments A-D) runs end-to-end and generates reports."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    out_dir = tmp_path / "experiments"
    summary = run_mvp_ablation(
        split="dev",
        limit=10,
        use_oracle=True,
        benchmark_version="v1",
        output_dir=out_dir,
        db_path=cfg.duckdb_path,
    )

    assert (out_dir / "MVP_ABLATION_REPORT.md").is_file()
    assert (out_dir / "mvp_ablation_report.json").is_file()
    assert set(summary["experiments"].keys()) == {"A", "B", "C", "D"}
    for exp_key in ("A", "B", "C", "D"):
        m = summary["experiments"][exp_key]["metrics"]
        assert m["execution_accuracy_pct"] == 100.0
        assert m["sql_validity_pct"] == 100.0
        assert m["unsafe_sql_executed"] == 0
