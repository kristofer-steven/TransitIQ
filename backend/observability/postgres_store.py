"""PostgreSQL production observability trace & conversation store (§14 & §17 PRD).

Automatically selected when `DATABASE_URL=postgresql://...` is configured in production/cloud;
falls back seamlessly to SQLite for local development and CI tests.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.memory.conversation_store import ConversationTurn, SQLiteConversationStore
from backend.observability.trace_store import (
    DEFAULT_TRACE_DB_PATH,
    QueryTraceRecord,
    SQLiteTraceStore,
)

POSTGRES_TRACES_DDL = """
CREATE TABLE IF NOT EXISTS query_traces (
    request_id TEXT PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    user_question TEXT NOT NULL,
    rewritten_question TEXT,
    retrieved_context_ids JSONB NOT NULL,
    model TEXT,
    provider TEXT,
    temperature DOUBLE PRECISION,
    prompt_version TEXT,
    generated_sql_attempts JSONB NOT NULL,
    validated_sql TEXT,
    validation_result TEXT NOT NULL,
    correction_attempts INTEGER NOT NULL,
    status TEXT NOT NULL,
    execution_time_ms DOUBLE PRECISION NOT NULL,
    total_latency_ms DOUBLE PRECISION NOT NULL,
    rows_returned INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    estimated_cost_usd DOUBLE PRECISION NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_query_traces_ts ON query_traces (timestamp DESC);
"""

POSTGRES_CONVERSATIONS_DDL = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    id BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    original_question TEXT NOT NULL,
    rewritten_question TEXT NOT NULL,
    sql TEXT,
    assumptions JSONB NOT NULL,
    status TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_conv_turns_cid
    ON conversation_turns (conversation_id, turn_index);
"""


def _import_psycopg() -> Any:
    try:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg, dict_row
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL store requires 'psycopg[binary]'. Install via: pip install -e '.[cloud]'"
        ) from exc


class PostgresTraceStore:
    """PostgreSQL persistence backend for TransitIQ query observability traces."""

    def __init__(self, database_url: str, *, auto_init: bool = True) -> None:
        self.database_url = database_url
        if auto_init:
            self._init_schema()

    def _connect(self) -> Any:
        psycopg, dict_row = _import_psycopg()
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(POSTGRES_TRACES_DDL)
            conn.commit()

    def log_trace(self, record: QueryTraceRecord) -> None:
        ts = record.timestamp or datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_traces (
                    request_id, timestamp, user_question, rewritten_question,
                    retrieved_context_ids, model, provider, temperature,
                    prompt_version, generated_sql_attempts, validated_sql,
                    validation_result, correction_attempts, status,
                    execution_time_ms, total_latency_ms, rows_returned,
                    prompt_tokens, completion_tokens, estimated_cost_usd, error
                ) VALUES (
                    %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s::jsonb, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (request_id) DO NOTHING;
                """,
                (
                    record.request_id,
                    ts,
                    record.user_question,
                    record.rewritten_question,
                    json.dumps(record.retrieved_context_ids),
                    record.model,
                    record.provider,
                    record.temperature,
                    record.prompt_version,
                    json.dumps(record.generated_sql_attempts),
                    record.validated_sql,
                    record.validation_result,
                    record.correction_attempts,
                    record.status,
                    record.execution_time_ms,
                    record.total_latency_ms,
                    record.rows_returned,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.estimated_cost_usd,
                    record.error,
                ),
            )
            conn.commit()

    def list_recent_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_traces ORDER BY timestamp DESC LIMIT %s;",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if isinstance(item.get("timestamp"), datetime):
                item["timestamp"] = item["timestamp"].isoformat()
            out.append(item)
        return out


class PostgresConversationStore:
    """PostgreSQL persistence backend for multi-turn conversation history."""

    def __init__(self, database_url: str, *, auto_init: bool = True) -> None:
        self.database_url = database_url
        if auto_init:
            self._init_schema()

    def _connect(self) -> Any:
        psycopg, dict_row = _import_psycopg()
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(POSTGRES_CONVERSATIONS_DDL)
            conn.commit()

    def next_turn_index(self, conversation_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_idx "
                "FROM conversation_turns WHERE conversation_id = %s;",
                (conversation_id,),
            ).fetchone()
        return int(row["next_idx"]) if row else 1

    def append_turn(self, turn: ConversationTurn) -> None:
        ts = turn.timestamp or datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id, turn_index, timestamp, original_question,
                    rewritten_question, sql, assumptions, status, row_count, cache_hit
                ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s);
                """,
                (
                    turn.conversation_id,
                    turn.turn_index,
                    ts,
                    turn.original_question,
                    turn.rewritten_question,
                    turn.sql,
                    json.dumps(turn.assumptions),
                    turn.status,
                    turn.row_count,
                    bool(turn.cache_hit),
                ),
            )
            conn.commit()

    def get_conversation(self, conversation_id: str) -> list[ConversationTurn]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = %s
                ORDER BY turn_index ASC;
                """,
                (conversation_id,),
            ).fetchall()
        turns: list[ConversationTurn] = []
        for r in rows:
            raw_ts = r["timestamp"]
            ts = raw_ts.isoformat() if isinstance(raw_ts, datetime) else str(raw_ts)
            assumptions = r["assumptions"] if isinstance(r["assumptions"], list) else []
            turns.append(
                ConversationTurn(
                    conversation_id=str(r["conversation_id"]),
                    turn_index=int(r["turn_index"]),
                    original_question=str(r["original_question"]),
                    rewritten_question=str(r["rewritten_question"]),
                    sql=r["sql"],
                    assumptions=assumptions,
                    status=str(r["status"]),
                    row_count=int(r["row_count"]),
                    cache_hit=bool(r["cache_hit"]),
                    timestamp=ts,
                )
            )
        return turns

    def list_recent_queries(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT conversation_id, turn_index, timestamp, original_question,
                       rewritten_question, sql, status, row_count, cache_hit
                FROM conversation_turns
                ORDER BY timestamp DESC
                LIMIT %s;
                """,
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if isinstance(item.get("timestamp"), datetime):
                item["timestamp"] = item["timestamp"].isoformat()
            out.append(item)
        return out


def is_postgres_url(url: str | None) -> bool:
    """Return True if url is a PostgreSQL connection URI."""
    return bool(url and url.strip().lower().startswith(("postgresql://", "postgres://")))


def create_trace_store(
    *,
    database_url: str | None = None,
    sqlite_path: Path = DEFAULT_TRACE_DB_PATH,
) -> SQLiteTraceStore | PostgresTraceStore:
    """Return PostgresTraceStore when DATABASE_URL is PostgreSQL, else SQLiteTraceStore."""
    resolved = database_url if database_url is not None else os.getenv("DATABASE_URL")
    if is_postgres_url(resolved):
        return PostgresTraceStore(str(resolved))
    return SQLiteTraceStore(db_path=sqlite_path)


def create_conversation_store(
    *,
    database_url: str | None = None,
    sqlite_path: Path = DEFAULT_TRACE_DB_PATH,
) -> SQLiteConversationStore | PostgresConversationStore:
    """Return PostgresConversationStore when DATABASE_URL is PostgreSQL, else SQLite."""
    resolved = database_url if database_url is not None else os.getenv("DATABASE_URL")
    if is_postgres_url(resolved):
        return PostgresConversationStore(str(resolved))
    return SQLiteConversationStore(db_path=sqlite_path)
