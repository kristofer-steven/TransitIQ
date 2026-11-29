"""Unit tests for Benchmark v0 leakage prevention, result-set comparison, and evaluation runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.preprocessing.build_duckdb import build_star_schema
from evaluation.benchmark.generate_v0 import build_benchmark_v0
from evaluation.benchmark.schemas import BenchmarkDataset, BenchmarkItem
from evaluation.metrics.sql_metrics import (
    categorize_failure,
    compare_result_sets,
    compute_schema_linking_metrics,
)
from evaluation.runner import EvaluationRunner, build_oracle_llm_adapter
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.pipeline import BaselineTextToSQLPipeline


def test_benchmark_v0_counts_and_zero_template_leakage() -> None:
    """Verify Benchmark v0 has >= 200 items, balanced splits, and zero template overlap."""
    dataset = build_benchmark_v0()
    assert len(dataset.items) == 220

    few_shot = dataset.by_split("few_shot")
    dev = dataset.by_split("dev")
    test = dataset.by_split("test")

    assert len(few_shot) == 57
    assert len(dev) == 60
    assert len(test) == 103
    assert dataset.verify_no_template_leakage() == []

    # Verify intentional template leakage across splits is caught
    leaked_dataset = BenchmarkDataset(
        version="v0_leaked",
        items=[
            BenchmarkItem(
                id="q_1",
                template_id="t_shared",
                split="few_shot",
                question="How many trips?",
                difficulty="easy",
                expected_status="ok",
                gold_sql="SELECT COUNT(*) FROM fact_trips",
                expected_tables=["fact_trips"],
            ),
            BenchmarkItem(
                id="q_2",
                template_id="t_shared",
                split="test",
                question="What is the total number of trips?",
                difficulty="easy",
                expected_status="ok",
                gold_sql="SELECT COUNT(*) FROM fact_trips",
                expected_tables=["fact_trips"],
            ),
        ],
    )
    violations = leaked_dataset.verify_no_template_leakage()
    assert len(violations) == 1
    assert "t_shared" in violations[0]


def test_result_set_comparator_rules() -> None:
    """Verify multiset matching, ordered matching, 1e-4 float tolerance, and column projection."""
    gold = [("Manhattan", 152382, 18.50000), ("Brooklyn", 94122, 22.10000)]
    # Reordered rows + float within 1e-4 relative tolerance + extra trailing column
    cand_reordered = [
        ("Brooklyn", 94122, 22.10005, "extra_ignored"),
        ("Manhattan", 152382, 18.49995, "extra_ignored"),
    ]

    # Unordered multiset comparison should pass
    assert compare_result_sets(gold, cand_reordered, order_matters=False) is True

    # Ordered comparison should fail when row order is swapped
    assert compare_result_sets(gold, cand_reordered, order_matters=True) is False

    # Ordered comparison with top-N candidate superset in exact order should pass
    cand_ordered_superset = [
        ("Manhattan", 152382, 18.50001),
        ("Brooklyn", 94122, 22.09999),
        ("Queens", 81441, 35.0),
    ]
    assert compare_result_sets(gold, cand_ordered_superset, order_matters=True) is True

    # Float difference exceeding 1e-4 relative tolerance should fail
    cand_bad_float = [("Manhattan", 152382, 19.5), ("Brooklyn", 94122, 22.1)]
    assert compare_result_sets(gold, cand_bad_float, order_matters=False) is False


def test_schema_linking_and_failure_categorizer() -> None:
    """Verify schema-linking recall/precision and failure categorization rules."""
    metrics = compute_schema_linking_metrics(
        expected_tables=["fact_trips", "dim_zone"],
        expected_columns=["fact_trips.pickup_zone_id", "dim_zone.borough"],
        retrieved_tables=["fact_trips", "dim_zone", "dim_date", "weather_daily"],
    )
    assert metrics.table_recall == pytest.approx(1.0)
    assert metrics.table_precision == pytest.approx(0.5)
    assert metrics.column_recall == pytest.approx(1.0)

    cat_hallucinated = categorize_failure(
        expected_status="ok",
        actual_status="error",
        is_ex_match=False,
        validation_errors=["Column 'pickup_area' does not exist on table 'fact_trips'."],
        expected_tables=["fact_trips"],
        actual_tables=["fact_trips"],
        expected_columns=["fact_trips.pickup_zone_id"],
        actual_columns=[],
        gold_row_count=5,
        actual_row_count=0,
    )
    assert cat_hallucinated == "hallucinated_object"

    cat_join = categorize_failure(
        expected_status="ok",
        actual_status="ok",
        is_ex_match=False,
        validation_errors=[],
        expected_tables=["fact_trips", "dim_zone"],
        actual_tables=["fact_trips"],
        expected_columns=["fact_trips.pickup_zone_id", "dim_zone.borough"],
        actual_columns=["fact_trips.pickup_zone_id"],
        gold_row_count=5,
        actual_row_count=5,
    )
    assert cat_join == "wrong_join"


def test_evaluation_runner_smoke(tmp_path: Path) -> None:
    """Run EvaluationRunner on a 15-item subset with Oracle adapter and verify 100% EX."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    dataset = build_benchmark_v0()
    dev_subset = dataset.by_split("dev")[:10] + [
        item for item in dataset.by_split("dev") if item.expected_status != "ok"
    ][:5]

    oracle_adapter = build_oracle_llm_adapter(dataset)
    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=oracle_adapter,
        db_path=cfg.duckdb_path,
    )
    runner = EvaluationRunner(pipeline=pipeline, db_path=cfg.duckdb_path)

    report = runner.evaluate_items(
        items=dev_subset,
        experiment_name="Experiment A Smoke Test",
        split_name="dev_smoke",
    )

    m = report["metrics"]
    assert m["total_questions"] == len(dev_subset)
    assert m["execution_accuracy_pct"] == 100.0
    assert m["sql_validity_pct"] == 100.0
    assert m["refusal_clarification_accuracy_pct"] == 100.0
    assert m["unsafe_sql_executed"] == 0
    assert report["failure_categories"] == {}
