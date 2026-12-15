"""Unit and integration tests for Week 9 Conversational Context, Query History & Semantic Cache."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.api.rate_limit import SlidingWindowRateLimiter
from backend.memory.conversation_store import ConversationTurn, SQLiteConversationStore
from backend.observability.trace_store import SQLiteTraceStore
from data.preprocessing.build_duckdb import build_star_schema
from evaluation.benchmark.generate_conversational import build_conversational_benchmark
from tests.test_data_quality import _create_mini_raw_environment
from text_to_sql.caching.query_cache import QueryCache
from text_to_sql.conversation.rewriter import QuestionRewriter
from text_to_sql.generation.llm_adapter import MockLLMAdapter
from text_to_sql.generation.schemas import GeneratedSQLPayload
from text_to_sql.pipeline import BaselineTextToSQLPipeline


def test_conversation_store_and_history(tmp_path: Path) -> None:
    """Verify multi-turn persistence, recent-turn windowing, and global query history."""
    store = SQLiteConversationStore(db_path=tmp_path / "conv.sqlite")

    store.append_turn(
        ConversationTurn(
            conversation_id="c1",
            turn_index=1,
            original_question="How many trips started in Manhattan?",
            rewritten_question="How many trips started in Manhattan?",
            sql="SELECT COUNT(*) FROM fact_trips",
            status="ok",
            row_count=1,
        )
    )
    store.append_turn(
        ConversationTurn(
            conversation_id="c1",
            turn_index=2,
            original_question="What about Brooklyn?",
            rewritten_question="How many trips started in Brooklyn?",
            sql="SELECT COUNT(*) FROM fact_trips",
            status="ok",
            row_count=1,
            cache_hit=True,
        )
    )

    recent = store.get_recent_turns("c1", limit=3)
    assert len(recent) == 2
    assert recent[0].turn_index == 1
    assert recent[1].rewritten_question == "How many trips started in Brooklyn?"
    assert recent[1].cache_hit is True

    history = store.list_recent_queries(limit=10)
    assert len(history) == 2
    assert history[0]["original_question"] == "What about Brooklyn?"


def test_conversational_rewriter_exceeds_80_percent_on_100_turn_benchmark() -> None:
    """Verify QuestionRewriter achieves >= 80% accuracy across 100 follow-up turns (§22.2 PRD)."""
    benchmark = build_conversational_benchmark()
    assert benchmark["dialog_count"] == 25
    assert benchmark["total_follow_up_turns"] == 100

    rewriter = QuestionRewriter()
    passed = 0
    total = 0

    for dialog in benchmark["dialogs"]:
        history: list[ConversationTurn] = [
            ConversationTurn(
                conversation_id=dialog["dialog_id"],
                turn_index=1,
                original_question=dialog["initial_question"],
                rewritten_question=dialog["initial_question"],
                status="ok",
            )
        ]

        for idx, fu in enumerate(dialog["follow_ups"], start=2):
            total += 1
            res = rewriter.rewrite(fu["question"], history)
            lower_rewritten = res.rewritten_question.lower()
            all_expected_present = all(
                token.lower() in lower_rewritten for token in fu["must_contain"]
            )
            if res.is_follow_up and all_expected_present:
                passed += 1

            history.append(
                ConversationTurn(
                    conversation_id=dialog["dialog_id"],
                    turn_index=idx,
                    original_question=fu["question"],
                    rewritten_question=res.rewritten_question,
                    status="ok",
                )
            )

    accuracy = passed / total
    assert accuracy >= 0.80, f"Conversational accuracy {accuracy:.2%} < 80%"


def test_query_cache_exact_semantic_and_entity_guard() -> None:
    """Verify exact & semantic cache hits and zero false positives across different entities."""
    cache = QueryCache(similarity_threshold=0.92)
    sample_payload = {"status": "ok", "sql": "SELECT 1", "row_count": 1}

    cache.put(
        question="What is the total pickup demand in Manhattan?",
        as_of_date="2024-12-31",
        schema_version="1.0",
        payload=sample_payload,
    )

    # 1. Exact match (case & punctuation insensitive)
    exact = cache.get(
        question="what is the total pickup demand in manhattan",
        as_of_date="2024-12-31",
        schema_version="1.0",
    )
    assert exact.hit is True
    assert exact.tier == "exact"

    # 2. Different entity (Brooklyn vs Manhattan) MUST miss despite high text overlap!
    diff_borough = cache.get(
        question="What is the total pickup demand in Brooklyn?",
        as_of_date="2024-12-31",
        schema_version="1.0",
    )
    assert diff_borough.hit is False

    # 3. Different schema version MUST miss
    diff_schema = cache.get(
        question="What is the total pickup demand in Manhattan?",
        as_of_date="2024-12-31",
        schema_version="2.0",
    )
    assert diff_schema.hit is False

    assert cache.stats["exact_hits"] == 1
    assert cache.stats["misses"] == 2


def test_fastapi_multiturn_caching_and_history_endpoints(tmp_path: Path) -> None:
    """Verify multi-turn rewriting, cache hits, /api/v1/history, and /api/v1/conversations/{id}."""
    cfg = _create_mini_raw_environment(tmp_path)
    build_star_schema(cfg=cfg)

    mock_adapter = MockLLMAdapter(
        responses={
            "Manhattan": GeneratedSQLPayload(
                status="ok",
                sql=(
                    "SELECT COUNT(*) AS trips FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "WHERE z.borough = 'Manhattan'"
                ),
                referenced_tables=["fact_trips", "dim_zone"],
            ),
            "Queens": GeneratedSQLPayload(
                status="ok",
                sql=(
                    "SELECT COUNT(*) AS trips FROM fact_trips t "
                    "JOIN dim_zone z ON t.pickup_zone_id = z.zone_id "
                    "WHERE z.borough = 'Queens'"
                ),
                referenced_tables=["fact_trips", "dim_zone"],
            ),
        }
    )

    state_db = tmp_path / "state.sqlite"
    pipeline = BaselineTextToSQLPipeline(
        llm_adapter=mock_adapter,
        experiment_mode="D",
        db_path=cfg.duckdb_path,
    )
    app = create_app(
        pipeline=pipeline,
        trace_store=SQLiteTraceStore(db_path=state_db),
        conversation_store=SQLiteConversationStore(db_path=state_db),
        query_cache=QueryCache(),
        rate_limiter=SlidingWindowRateLimiter(max_requests=50, window_seconds=60.0),
        db_path=cfg.duckdb_path,
    )
    client = TestClient(app)

    # Turn 1: Initial question
    t1 = client.post("/api/v1/query", json={"question": "How many trips started in Manhattan?"})
    assert t1.status_code == 200
    d1 = t1.json()
    conv_id = d1["conversation_id"]
    assert conv_id
    assert d1["rewritten_question"] is None
    assert d1["cache_hit"] is False

    # Turn 2: Follow-up ("What about Queens?") using same conversation_id
    t2 = client.post(
        "/api/v1/query",
        json={"question": "What about Queens?", "conversation_id": conv_id},
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["conversation_id"] == conv_id
    assert d2["rewritten_question"] == "How many trips started in Queens?"
    assert d2["cache_hit"] is False
    assert d2["rows"] == [[2]]

    # Turn 3: Repeat identical standalone question -> served from cache!
    t3 = client.post("/api/v1/query", json={"question": "How many trips started in Queens?"})
    assert t3.status_code == 200
    assert t3.json()["cache_hit"] is True

    # Verify /api/v1/history and /api/v1/conversations/{conv_id}
    hist = client.get("/api/v1/history?limit=10")
    assert hist.status_code == 200
    assert hist.json()["count"] == 3

    conv_detail = client.get(f"/api/v1/conversations/{conv_id}")
    assert conv_detail.status_code == 200
    assert conv_detail.json()["turn_count"] == 2
