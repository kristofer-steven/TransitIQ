"""FastAPI REST service for TransitIQ natural-language mobility analytics (§15, §16, §17 PRD)."""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from backend.api.rate_limit import SlidingWindowRateLimiter
from backend.api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    TracesResponse,
    TraceSummaryItem,
)
from backend.observability.trace_store import (
    DEFAULT_TRACE_DB_PATH,
    QueryTraceRecord,
    SQLiteTraceStore,
)
from data.db import execute_readonly_query
from data.ingestion.config import settings as ingestion_settings
from text_to_sql.explanation.explainer import generate_grounded_explanation
from text_to_sql.pipeline import BaselineTextToSQLPipeline
from text_to_sql.visualization.chart_selector import select_visualization

logger = logging.getLogger(__name__)


def _serialize_cell(val: Any) -> Any:
    """Convert Python/DuckDB cell values into JSON-safe primitives."""
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    return val


def create_app(
    pipeline: BaselineTextToSQLPipeline | None = None,
    trace_store: SQLiteTraceStore | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """Application factory enabling clean dependency injection for production and tests."""
    app = FastAPI(
        title="TransitIQ API",
        description="Natural Language Urban Mobility Intelligence Platform (MVP)",
        version="0.1.0",
    )

    resolved_db_path = db_path or ingestion_settings.duckdb_path
    resolved_trace_path = Path(
        os.getenv("TRANSITIQ_SQLITE_TRACE_PATH", str(DEFAULT_TRACE_DB_PATH))
    )

    active_pipeline = pipeline or BaselineTextToSQLPipeline(
        experiment_mode="D",
        db_path=resolved_db_path,
    )
    active_trace_store = trace_store or SQLiteTraceStore(db_path=resolved_trace_path)
    active_rate_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=int(os.getenv("TRANSITIQ_RATE_LIMIT_MAX_REQ", "30")),
        window_seconds=float(os.getenv("TRANSITIQ_RATE_LIMIT_WINDOW_SEC", "60.0")),
    )

    app.state.pipeline = active_pipeline
    app.state.trace_store = active_trace_store
    app.state.rate_limiter = active_rate_limiter
    app.state.db_path = resolved_db_path

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        """Check service liveness and read-only DuckDB connectivity (§15.4 PRD)."""
        try:
            res = execute_readonly_query(
                "SELECT COUNT(*) FROM fact_trips;",
                db_path=app.state.db_path,
                timeout_seconds=5.0,
            )
            fact_count = int(res.rows[0][0]) if res.rows else 0
            return HealthResponse(
                status="ok",
                duckdb_connected=True,
                duckdb_path=str(app.state.db_path),
                fact_trips_count=fact_count,
            )
        except Exception as exc:
            logger.warning("Health check DuckDB probe failed: %s", exc)
            return HealthResponse(
                status="degraded",
                duckdb_connected=False,
                duckdb_path=str(app.state.db_path),
                fact_trips_count=None,
            )

    @app.post("/api/v1/query", response_model=QueryResponse)
    def run_query(body: QueryRequest, request: Request) -> QueryResponse:
        """Convert a natural-language question to validated SQL, execute, explain, and chart."""
        client_ip = request.client.host if request.client else "unknown"
        if not app.state.rate_limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before submitting additional queries.",
            )

        request_id = uuid.uuid4().hex[:12]
        result = app.state.pipeline.run(body.question, execute_db=True)

        serialized_rows = [
            [_serialize_cell(cell) for cell in row]
            for row in result.rows
        ]

        viz = (
            select_visualization(
                columns=result.columns,
                rows=result.rows,
                question=result.question,
            )
            if result.status == "ok"
            else None
        )

        explanation = generate_grounded_explanation(
            question=result.question,
            columns=result.columns,
            rows=result.rows,
            assumptions=result.assumptions,
            truncated=result.truncated,
            status=result.status,
            clarification_question=result.clarification_question,
            refusal_reason=result.refusal_reason,
            error=result.error,
        )

        sql_attempt_strings = [
            att.generated_sql for att in result.sql_attempts if att.generated_sql
        ]
        if not sql_attempt_strings and result.generated_sql:
            sql_attempt_strings = [result.generated_sql]

        validation_result_str = (
            "valid"
            if result.status == "ok"
            else (
                "invalid: " + "; ".join(result.validation_errors)
                if result.validation_errors
                else result.status
            )
        )

        meta = result.llm_metadata
        trace = QueryTraceRecord(
            request_id=request_id,
            user_question=result.question,
            status=result.status,
            retrieved_context_ids=result.retrieved_context_ids,
            generated_sql_attempts=sql_attempt_strings,
            validated_sql=result.validated_sql,
            validation_result=validation_result_str,
            correction_attempts=result.correction_attempts,
            execution_time_ms=result.execution_time_ms,
            total_latency_ms=result.total_latency_ms,
            rows_returned=result.row_count,
            model=meta.model if meta else None,
            provider=meta.provider if meta else None,
            temperature=meta.temperature if meta else None,
            prompt_version=meta.prompt_version if meta else None,
            prompt_tokens=meta.prompt_tokens if meta else 0,
            completion_tokens=meta.completion_tokens if meta else 0,
            estimated_cost_usd=meta.estimated_cost_usd if meta else 0.0,
            error=result.error,
        )
        app.state.trace_store.log_trace(trace)

        logger.info(
            json.dumps(
                {
                    "event": "query_completed",
                    "request_id": request_id,
                    "status": result.status,
                    "row_count": result.row_count,
                    "correction_attempts": result.correction_attempts,
                    "execution_time_ms": result.execution_time_ms,
                    "total_latency_ms": result.total_latency_ms,
                }
            )
        )

        return QueryResponse(
            request_id=request_id,
            status=result.status,
            question=result.question,
            as_of_date=result.as_of_date,
            assumptions=result.assumptions,
            sql=result.validated_sql or result.generated_sql,
            execution_time_ms=result.execution_time_ms,
            total_latency_ms=result.total_latency_ms,
            row_count=result.row_count,
            truncated=result.truncated,
            columns=result.columns,
            rows=serialized_rows,
            visualization=viz,
            explanation=explanation,
            correction_attempts=result.correction_attempts,
            clarification_question=result.clarification_question,
            refusal_reason=result.refusal_reason,
            error=result.error,
        )

    @app.get("/api/v1/traces", response_model=TracesResponse)
    def list_traces(limit: int = 20) -> TracesResponse:
        """Return recent observability trace records from SQLite (§17 PRD)."""
        clamped_limit = max(1, min(limit, 200))
        raw_traces = app.state.trace_store.list_recent_traces(limit=clamped_limit)
        items = [
            TraceSummaryItem(
                request_id=t["request_id"],
                timestamp=t["timestamp"],
                user_question=t["user_question"],
                status=t["status"],
                model=t["model"],
                prompt_version=t["prompt_version"],
                correction_attempts=t["correction_attempts"],
                execution_time_ms=t["execution_time_ms"],
                total_latency_ms=t["total_latency_ms"],
                rows_returned=t["rows_returned"],
                prompt_tokens=t["prompt_tokens"],
                completion_tokens=t["completion_tokens"],
                estimated_cost_usd=t["estimated_cost_usd"],
                error=t["error"],
            )
            for t in raw_traces
        ]
        return TracesResponse(count=len(items), traces=items)

    return app


app = create_app()
