"""SQLite store for multi-turn conversation context and global query history (F-011 & F-012)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.observability.trace_store import DEFAULT_TRACE_DB_PATH

CREATE_CONVERSATION_TURNS_SQL = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    original_question TEXT NOT NULL,
    rewritten_question TEXT NOT NULL,
    sql TEXT,
    assumptions_json TEXT NOT NULL,
    status TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0
);
"""

CREATE_CONV_IDX_SQL = """
CREATE INDEX IF NOT EXISTS idx_conversation_turns_conv_id
ON conversation_turns (conversation_id, turn_index);
"""


@dataclass(frozen=True)
class ConversationTurn:
    """A single turn within a multi-turn TransitIQ analytics conversation."""

    conversation_id: str
    turn_index: int
    original_question: str
    rewritten_question: str
    status: str
    sql: str | None = None
    assumptions: list[str] = field(default_factory=list)
    row_count: int = 0
    cache_hit: bool = False
    timestamp: str | None = None


class SQLiteConversationStore:
    """Persists multi-turn conversation turns and recent query history in SQLite."""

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
            conn.execute(CREATE_CONVERSATION_TURNS_SQL)
            conn.execute(CREATE_CONV_IDX_SQL)
            conn.commit()

    def _row_to_turn(self, row: sqlite3.Row) -> ConversationTurn:
        raw_assumptions = row["assumptions_json"]
        assumptions: list[str] = json.loads(raw_assumptions) if raw_assumptions else []
        return ConversationTurn(
            conversation_id=str(row["conversation_id"]),
            turn_index=int(row["turn_index"]),
            original_question=str(row["original_question"]),
            rewritten_question=str(row["rewritten_question"]),
            sql=str(row["sql"]) if row["sql"] is not None else None,
            assumptions=assumptions,
            status=str(row["status"]),
            row_count=int(row["row_count"]),
            cache_hit=bool(row["cache_hit"]),
            timestamp=str(row["timestamp"]),
        )

    def next_turn_index(self, conversation_id: str) -> int:
        """Return the next 1-based turn index for `conversation_id`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) AS max_idx "
                "FROM conversation_turns WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return (int(row["max_idx"]) if row is not None else 0) + 1

    def append_turn(self, turn: ConversationTurn) -> ConversationTurn:
        """Persist a new ConversationTurn and return the stored turn with timestamp."""
        ts = turn.timestamp or datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id, turn_index, timestamp, original_question,
                    rewritten_question, sql, assumptions_json, status, row_count, cache_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    1 if turn.cache_hit else 0,
                ),
            )
            conn.commit()
        return ConversationTurn(
            conversation_id=turn.conversation_id,
            turn_index=turn.turn_index,
            original_question=turn.original_question,
            rewritten_question=turn.rewritten_question,
            sql=turn.sql,
            assumptions=turn.assumptions,
            status=turn.status,
            row_count=turn.row_count,
            cache_hit=turn.cache_hit,
            timestamp=ts,
        )

    def get_recent_turns(
        self,
        conversation_id: str,
        limit: int = 3,
    ) -> list[ConversationTurn]:
        """Return up to the last `limit` turns for `conversation_id` in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY turn_index DESC
                LIMIT ?
                """,
                (conversation_id, int(limit)),
            ).fetchall()
        turns = [self._row_to_turn(r) for r in rows]
        turns.reverse()
        return turns

    def get_conversation(self, conversation_id: str) -> list[ConversationTurn]:
        """Return all turns for `conversation_id` in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY turn_index ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [self._row_to_turn(r) for r in rows]

    def list_recent_queries(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent queries across all conversations for Query History (F-012)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_turns
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "conversation_id": str(r["conversation_id"]),
                "turn_index": int(r["turn_index"]),
                "timestamp": str(r["timestamp"]),
                "original_question": str(r["original_question"]),
                "rewritten_question": str(r["rewritten_question"]),
                "sql": str(r["sql"]) if r["sql"] is not None else None,
                "status": str(r["status"]),
                "row_count": int(r["row_count"]),
                "cache_hit": bool(r["cache_hit"]),
            }
            for r in rows
        ]
