"""Unit tests for Week 5 Hybrid Context Retrieval, FK join completion, and Schema-Linking Recall."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest

from data.preprocessing.build_duckdb import build_star_schema
from evaluation.benchmark.generate_v0 import build_benchmark_v0
from evaluation.benchmark.schemas import BenchmarkItem
from evaluation.metrics.sql_metrics import compute_schema_linking_metrics
from evaluation.runner import EvaluationRunner, build_oracle_llm_adapter
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.pipeline import BaselineTextToSQLPipeline
from text_to_sql.retrieval.corpus import (
    build_few_shot_corpus,
    build_glossary_corpus,
    build_schema_corpus,
)
from text_to_sql.retrieval.hybrid_search import HybridSearchIndex
from text_to_sql.retrieval.retriever import ContextRetriever


def test_few_shot_corpus_strict_isolation() -> None:
    """Ensure only 'few_shot' split items can be indexed into the few-shot corpus (§11.1 PRD)."""
    dataset = build_benchmark_v0()
    fs_docs = build_few_shot_corpus(items=dataset.by_split("few_shot"))
    assert len(fs_docs) == 52  # 52 answerable items in few_shot split

    dev_ids = {f"few_shot:{item.id}" for item in dataset.by_split("dev")}
    test_ids = {f"few_shot:{item.id}" for item in dataset.by_split("test")}
    indexed_ids = {doc.doc_id for doc in fs_docs}

    assert indexed_ids.isdisjoint(dev_ids)
    assert indexed_ids.isdisjoint(test_ids)

    # Attempting to index a 'dev' or 'test' item must raise ValueError
    leaked_item = BenchmarkItem(
        id="q_leak",
        template_id="t_999",
        split="test",
        question="How many trips?",
        difficulty="easy",
        expected_status="ok",
        gold_sql="SELECT COUNT(*) FROM fact_trips",
        expected_tables=["fact_trips"],
    )
    with pytest.raises(ValueError, match="Benchmark leakage violation"):
        build_few_shot_corpus(items=[leaked_item])


def test_hybrid_search_rrf_ranking() -> None:
    """Verify hybrid search (BM25 + dense cosine RRF) ranks target documents at top."""
    schema_docs = build_schema_corpus()
    schema_idx = HybridSearchIndex(schema_docs)

    weather_hits = schema_idx.search(
        "precipitation rainfall snow temperature Central Park",
        top_k=3,
    )
    assert weather_hits[0].document.table_name == "weather_daily"

    zone_hits = schema_idx.search("Manhattan Brooklyn borough neighborhood taxi zone", top_k=3)
    assert zone_hits[0].document.table_name == "dim_zone"

    glossary_docs = build_glossary_corpus()
    glossary_idx = HybridSearchIndex(glossary_docs)
    tip_hits = glossary_idx.search("What is the average tip on credit card rides?", top_k=3)
    assert tip_hits[0].document.glossary_term in ("average_tip", "tip_rate")


def test_context_retriever_fk_join_and_glossary_expansion() -> None:
    """Verify ContextRetriever pulls relevant tables, FK joins, glossary terms, and few-shots."""
    retriever = ContextRetriever()
    ctx = retriever.retrieve(
        "Which boroughs had the highest pickup demand during evening peak on weekdays?",
        top_k_few_shot=2,
    )

    retrieved_tables = set(ctx.table_names())
    assert {"fact_trips", "dim_zone", "dim_date"}.issubset(retrieved_tables)
    # Unrelated tables like trips_quarantine or dim_vendor should not be pulled in
    assert "trips_quarantine" not in retrieved_tables
    assert "dim_vendor" not in retrieved_tables

    assert len(ctx.joins) >= 2
    glossary_names = set(ctx.glossary_term_names())
    assert {"demand", "evening_peak", "weekday"}.issubset(glossary_names)
    assert len(ctx.few_shot_examples) == 2


def test_schema_linking_recall_exceeds_95_percent_on_benchmark() -> None:
    """Verify Schema-Linking Recall >= 95% across all answerable Benchmark v0 items (§11.2)."""
    dataset = build_benchmark_v0()
    retriever = ContextRetriever()

    answerable_items = [item for item in dataset.items if item.expected_status == "ok"]
    assert len(answerable_items) >= 190

    for include_glossary in (False, True):
        tbl_recalls: list[float] = []
        col_recalls: list[float] = []
        tbl_precisions: list[float] = []

        for item in answerable_items:
            ctx = retriever.retrieve(
                item.question,
                include_glossary=include_glossary,
                include_few_shot=include_glossary,
            )
            metrics = compute_schema_linking_metrics(
                expected_tables=item.expected_tables,
                expected_columns=item.expected_columns,
                retrieved_tables=ctx.table_names(),
            )
            tbl_recalls.append(metrics.table_recall)
            col_recalls.append(metrics.column_recall)
            tbl_precisions.append(metrics.table_precision)

        avg_tbl_recall = statistics.mean(tbl_recalls)
        avg_col_recall = statistics.mean(col_recalls)
        avg_tbl_precision = statistics.mean(tbl_precisions)

        assert avg_tbl_recall >= 0.95, f"Table recall {avg_tbl_recall:.4f} < 0.95"
        assert avg_col_recall >= 0.95, f"Column recall {avg_col_recall:.4f} < 0.95"
        # Full schema precision on ~1.7 expected tables out of 9 is ~19%; RAG precision is > 50%
        assert avg_tbl_precision >= 0.50


def test_experiments_b_and_c_pipeline_token_reduction(tmp_path: Path) -> None:
    """Verify Experiments B and C run end-to-end and use fewer prompt tokens than Experiment A."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    dataset = build_benchmark_v0()
    dev_subset = dataset.by_split("dev")[:10]
    oracle_adapter = build_oracle_llm_adapter(dataset)

    reports = {}
    for mode in ("A", "B", "C"):
        pipeline = BaselineTextToSQLPipeline(
            llm_adapter=oracle_adapter,
            experiment_mode=mode,  # type: ignore[arg-type]
            db_path=cfg.duckdb_path,
        )
        runner = EvaluationRunner(pipeline=pipeline, db_path=cfg.duckdb_path)
        reports[mode] = runner.evaluate_items(
            items=dev_subset,
            experiment_name=f"Experiment {mode}",
            split_name="dev_10",
        )

    assert reports["A"]["metrics"]["execution_accuracy_pct"] == 100.0
    assert reports["B"]["metrics"]["execution_accuracy_pct"] == 100.0
    assert reports["C"]["metrics"]["execution_accuracy_pct"] == 100.0

    # Schema-pruned prompts (B and C) must use fewer prompt tokens than Full Schema (A)
    tokens_a = reports["A"]["metrics"]["avg_prompt_tokens"]
    tokens_b = reports["B"]["metrics"]["avg_prompt_tokens"]
    tokens_c = reports["C"]["metrics"]["avg_prompt_tokens"]
    assert tokens_b < tokens_a
    assert tokens_c < tokens_a

    # And table precision on B & C must be higher than full-schema A
    prec_a = reports["A"]["metrics"]["schema_linking_table_precision_pct"]
    prec_b = reports["B"]["metrics"]["schema_linking_table_precision_pct"]
    prec_c = reports["C"]["metrics"]["schema_linking_table_precision_pct"]
    assert prec_b > prec_a
    assert prec_c > prec_a
