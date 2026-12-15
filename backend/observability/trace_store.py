"""SQLite observability trace store recording every TransitIQ query request (§17 PRD)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_TRACE_DB_PATH = Path("data/processed/traces.sqlite")

CREATE_TRACES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS query_traces (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    user_question TEXT NOT NULL,
    rewritten_question TEXT,
    retrieved_context_ids TEXT NOT NULL,
    model TEXT,
    provider TEXT,
    temperature REAL,
    prompt_version TEXT,
    generated_sql_attempts TEXT NOT NULL,
    validated_sql TEXT,
    validation_result TEXT NOT NULL,
    correction_attempts INTEGER NOT NULL,
    status TEXT NOT NULL,
    execution_time_ms REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    rows_returned INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    error TEXT
);
"""


@dataclass(frozen=True)
class QueryTraceRecord:
    """Internal observability trace record matching PRD §17 specification."""

    request_id: str
    user_question: str
    status: str
    retrieved_context_ids: list[str]
    generated_sql_attempts: list[str]
    validated_sql: str | None
    validation_result: str
    correction_attempts: int
    execution_time_ms: float
    total_latency_ms: float
    rows_returned: int
    rewritten_question: str | None = None
    model: str | None = None
    provider: str | None = None
    temperature: float | None = None
    prompt_version: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None
    timestamp: str | None = None


class SQLiteTraceStore:
    """Lightweight SQLite persistence for query observability traces (MVP/V2)."""

    def __init__(self, db_path: Path = DEFAULT_TRACE_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(CREATE_TRACES_TABLE_SQL)
            # Lightweight V2 migration for existing MVP trace databases
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(query_traces)").fetchall()
            }
            if "rewritten_question" not in cols:
                conn.execute("ALTER TABLE query_traces ADD COLUMN rewritten_question TEXT;")
            conn.commit()

    def log_trace(self, record: QueryTraceRecord) -> None:
        """Persist a single QueryTraceRecord into the SQLite query_traces table."""
        ts = record.timestamp or datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_traces (
                    request_id, timestamp, user_question, rewritten_question,
                    retrieved_context_ids, model, provider, temperature, prompt_version,
                    generated_sql_attempts, validated_sql, validation_result,
                    correction_attempts, status, execution_time_ms, total_latency_ms,
                    rows_returned, prompt_tokens, completion_tokens,
                    estimated_cost_usd, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def get_trace(self, request_id: str) -> dict[str, Any] | None:
        """Fetch a single trace by request_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM query_traces WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent `limit` query traces ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_traces ORDER BY timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]
