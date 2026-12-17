"""Unit tests for Week 10 Advanced Self-Correction (Experiment E) and Benchmark v2 (1,000+)."""

from __future__ import annotations

from pathlib import Path

from data.preprocessing.build_duckdb import build_star_schema
from data.schemas.loader import load_catalog
from evaluation.benchmark.generate_v2 import build_benchmark_v2
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.correction.error_parser import parse_error_and_suggest_context
from text_to_sql.correction.plausibility import check_result_plausibility
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.generation.query_guard import evaluate_query_guard
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline


def test_error_parser_and_targeted_re_retrieval() -> None:
    """Verify error parser extracts missing columns and expands missing tables automatically."""
    catalog = load_catalog()
    fact_only = [catalog.get_table("fact_trips")]

    re_ret = parse_error_and_suggest_context(
        error_message=(
            "SQL Validation Error: Column 'pickup_area' does not exist on table 'fact_trips'."
        ),
        current_tables=fact_only,
        catalog=catalog,
    )
    assert "pickup_area" in re_ret.missing_columns
    expanded_names = {t.name for t in re_ret.expanded_tables}
    assert {"fact_trips", "dim_zone"}.issubset(expanded_names)
    assert any("dim_zone.zone" in h for h in re_ret.suggested_hints)


def test_plausibility_checker_detects_case_mismatch_and_negative_metrics() -> None:
    """Verify plausibility checker catches empty results with lowercase borough and negative avg."""
    # 1. Empty result with lowercase 'queens' -> flagged with canonical suggestion 'Queens'
    empty_res = check_result_plausibility(
        sql="SELECT z.zone, COUNT(*) FROM fact_trips t JOIN dim_zone z "
        "ON t.pickup_zone_id = z.zone_id WHERE z.borough = 'queens' GROUP BY z.zone",
        columns=["zone", "count"],
        rows=[],
    )
    assert empty_res.is_plausible is False
    assert any("'queens' -> 'Queens'" in w for w in empty_res.warnings)

    # 2. Negative average fare on clean fact_trips -> flagged
    neg_res = check_result_plausibility(
        sql="SELECT AVG(fare_amount) AS avg_fare FROM fact_trips",
        columns=["avg_fare"],
        rows=[(-12.5,)],
    )
    assert neg_res.is_plausible is False
    assert any("negative value" in w for w in neg_res.warnings)

    # 3. Normal plausible result -> passes
    ok_res = check_result_plausibility(
        sql="SELECT z.borough, COUNT(*) AS trips FROM fact_trips t JOIN dim_zone z "
        "ON t.pickup_zone_id = z.zone_id GROUP BY z.borough",
        columns=["borough", "trips"],
        rows=[("Queens", 2)],
    )
    assert ok_res.is_plausible is True


def test_experiment_e_recovers_from_empty_result_casing_error(tmp_path: Path) -> None:
    """Verify Experiment E catches a case-mismatched empty result and fixes it on retry."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    calls = 0

    def _case_bug_handler(_question: str) -> GeneratedSQLPayload:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Valid SQL syntax, but lowercase 'queens' returns 0 rows!
            return GeneratedSQLPayload(
                status="ok",
                sql=(
                    "SELECT z.zone, COUNT(*) AS trips "
                    "FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "WHERE z.borough = 'queens' "
                    "GROUP BY z.zone"
                ),
                referenced_tables=["fact_trips", "dim_zone"],
            )
        # Retry fixes 'queens' -> 'Queens' after receiving plausibility feedback
        return GeneratedSQLPayload(
            status="ok",
            sql=(
                "SELECT z.zone, COUNT(*) AS trips "
                "FROM fact_trips t "
                "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                "WHERE z.borough = 'Queens' "
                "GROUP BY z.zone"
            ),
            referenced_tables=["fact_trips", "dim_zone"],
            assumptions=["corrected borough filter casing 'queens' -> 'Queens'"],
        )

    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=MockLLMAdapter(handler=_case_bug_handler),
        experiment_mode="E",
        db_path=cfg.duckdb_path,
    )

    res = pipeline.run("Show trips by zone in Queens")
    assert res.status == "ok"
    assert res.correction_attempts == 1
    assert res.row_count == 2
    assert len(res.sql_attempts) == 2
    assert len(res.sql_attempts[0].plausibility_warnings) > 0


def test_benchmark_v2_exceeds_1000_questions_and_zero_leakage() -> None:
    """Verify Benchmark v2 has 1,000+ questions, zero template leakage, and >=90% guard accuracy."""
    dataset = build_benchmark_v2()
    assert len(dataset.items) >= 1000
    assert dataset.verify_no_template_leakage() == []

    unanswerable = [i for i in dataset.items if i.expected_status != "ok"]
    assert len(unanswerable) == 100

    correct = sum(
        1
        for item in unanswerable
        if evaluate_query_guard(item.question).status == item.expected_status
    )
    assert (correct / len(unanswerable)) >= 0.90
