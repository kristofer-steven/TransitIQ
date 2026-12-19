"""FastAPI REST service for TransitIQ natural-language mobility analytics (§15, §16, §17, V2)."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response

from backend.api.rate_limit import SlidingWindowRateLimiter
from backend.api.schemas import (
    AnomaliesResponse,
    AnomalyItem,
    ConversationDetailResponse,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    HistoryItem,
    HistoryResponse,
    QueryRequest,
    QueryResponse,
    TracesResponse,
    TraceSummaryItem,
    VisualizationSpec,
)
from backend.memory.conversation_store import ConversationTurn, SQLiteConversationStore
from backend.observability.metrics import TransitIQMetrics
from backend.observability.postgres_store import (
    create_conversation_store,
    create_trace_store,
)
from backend.observability.trace_store import (
    DEFAULT_TRACE_DB_PATH,
    QueryTraceRecord,
    SQLiteTraceStore,
)
from data.db import execute_readonly_query
from data.ingestion.config import settings as ingestion_settings
from ml.anomaly_detection.detectors import (
    ForecastResidualDetector,
    IsolationForestDetector,
    STLRobustZScoreDetector,
)
from ml.anomaly_detection.schemas import load_events_calendar
from ml.forecasting.features import (
    generate_synthetic_zone_hourly_panel,
    load_zone_hourly_panel_from_duckdb,
)
from ml.forecasting.models import (
    DEFAULT_MODEL_PATH,
    DemandForecaster,
    SeasonalNaiveForecaster,
    forecast_zone_horizon,
)
from text_to_sql.caching.query_cache import QueryCache
from text_to_sql.conversation.rewriter import QuestionRewriter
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
    conversation_store: SQLiteConversationStore | None = None,
    query_cache: QueryCache | None = None,
    rewriter: QuestionRewriter | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """Application factory enabling clean dependency injection for production and tests."""
    app = FastAPI(
        title="TransitIQ API",
        description="Natural Language Urban Mobility Intelligence Platform (V2)",
        version="0.2.0",
    )

    resolved_db_path = db_path or ingestion_settings.duckdb_path
    resolved_state_path = Path(
        os.getenv("TRANSITIQ_SQLITE_TRACE_PATH", str(DEFAULT_TRACE_DB_PATH))
    )

    active_pipeline = pipeline or BaselineTextToSQLPipeline(
        experiment_mode="D",
        db_path=resolved_db_path,
    )
    active_trace_store = trace_store or create_trace_store(sqlite_path=resolved_state_path)
    active_conv_store = conversation_store or create_conversation_store(
        sqlite_path=resolved_state_path
    )
    active_cache = query_cache if query_cache is not None else QueryCache()
    active_rewriter = rewriter or QuestionRewriter()
    active_rate_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=int(os.getenv("TRANSITIQ_RATE_LIMIT_MAX_REQ", "30")),
        window_seconds=float(os.getenv("TRANSITIQ_RATE_LIMIT_WINDOW_SEC", "60.0")),
    )

    app.state.pipeline = active_pipeline
    app.state.trace_store = active_trace_store
    app.state.conversation_store = active_conv_store
    app.state.query_cache = active_cache
    app.state.rewriter = active_rewriter
    app.state.rate_limiter = active_rate_limiter
    app.state.db_path = resolved_db_path
    app.state.metrics = TransitIQMetrics()

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        """Expose Prometheus metrics for Grafana / alerting scraping (§14 & §17 PRD)."""
        payload, content_type = app.state.metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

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
                version="0.2.0",
            )
        except Exception as exc:
            logger.warning("Health check DuckDB probe failed: %s", exc)
            return HealthResponse(
                status="degraded",
                duckdb_connected=False,
                duckdb_path=str(app.state.db_path),
                fact_trips_count=None,
                version="0.2.0",
            )

    @app.post("/api/v1/query", response_model=QueryResponse)
    def run_query(body: QueryRequest, request: Request) -> QueryResponse:
        """Convert a natural-language question (with multi-turn context & caching) to SQL."""
        client_ip = request.client.host if request.client else "unknown"
        if not app.state.rate_limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before submitting additional queries.",
            )

        start_ns = time.perf_counter_ns()
        request_id = uuid.uuid4().hex[:12]
        conversation_id = (body.conversation_id or "").strip() or uuid.uuid4().hex[:12]

        # 1. Multi-turn conversational rewrite (F-011)
        prior_turns = app.state.conversation_store.get_recent_turns(conversation_id, limit=3)
        rewrite_res = app.state.rewriter.rewrite(body.question, prior_turns)
        effective_question = rewrite_res.rewritten_question
        rewritten_display = (
            effective_question if rewrite_res.is_follow_up else None
        )

        # 2. Exact & entity-guarded semantic query cache lookup (V2)
        as_of_str = app.state.pipeline.as_of_date.isoformat()
        schema_ver = app.state.pipeline.catalog.version
        cache_lookup = app.state.query_cache.get(
            question=effective_question,
            as_of_date=as_of_str,
            schema_version=schema_ver,
        )

        if cache_lookup.hit and cache_lookup.payload is not None:
            cached = cache_lookup.payload
            elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)
            turn_idx = app.state.conversation_store.next_turn_index(conversation_id)
            app.state.conversation_store.append_turn(
                ConversationTurn(
                    conversation_id=conversation_id,
                    turn_index=turn_idx,
                    original_question=body.question.strip(),
                    rewritten_question=effective_question,
                    sql=cached.get("sql"),
                    assumptions=list(cached.get("assumptions") or []),
                    status=str(cached.get("status", "ok")),
                    row_count=int(cached.get("row_count", 0)),
                    cache_hit=True,
                )
            )
            app.state.trace_store.log_trace(
                QueryTraceRecord(
                    request_id=request_id,
                    user_question=body.question.strip(),
                    rewritten_question=rewritten_display,
                    status=str(cached.get("status", "ok")),
                    retrieved_context_ids=[],
                    generated_sql_attempts=[],
                    validated_sql=cached.get("sql"),
                    validation_result=f"cache_{cache_lookup.tier}",
                    correction_attempts=0,
                    execution_time_ms=0.0,
                    total_latency_ms=elapsed_ms,
                    rows_returned=int(cached.get("row_count", 0)),
                )
            )
            app.state.metrics.record_cache_hit(
                tier=str(cache_lookup.tier),
                status=str(cached.get("status", "ok")),
                experiment_mode=str(getattr(app.state.pipeline, "experiment_mode", "D")),
                total_latency_ms=elapsed_ms,
            )
            viz_obj = (
                VisualizationSpec.model_validate(cached["visualization"])
                if cached.get("visualization") is not None
                else None
            )
            return QueryResponse(
                request_id=request_id,
                conversation_id=conversation_id,
                status=cached["status"],
                question=body.question.strip(),
                rewritten_question=rewritten_display,
                as_of_date=as_of_str,
                assumptions=list(cached.get("assumptions") or []),
                sql=cached.get("sql"),
                execution_time_ms=0.0,
                total_latency_ms=elapsed_ms,
                row_count=int(cached.get("row_count", 0)),
                truncated=bool(cached.get("truncated", False)),
                cache_hit=True,
                columns=list(cached.get("columns") or []),
                rows=list(cached.get("rows") or []),
                visualization=viz_obj,
                explanation=str(cached.get("explanation") or ""),
                correction_attempts=0,
            )

        # 3. Full Text-to-SQL pipeline execution on cache miss
        result = app.state.pipeline.run(effective_question, execute_db=True)

        serialized_rows = [
            [_serialize_cell(cell) for cell in row]
            for row in result.rows
        ]

        viz = (
            select_visualization(
                columns=result.columns,
                rows=result.rows,
                question=effective_question,
            )
            if result.status == "ok"
            else None
        )

        explanation = generate_grounded_explanation(
            question=effective_question,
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
            user_question=body.question.strip(),
            rewritten_question=rewritten_display,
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
        app.state.metrics.record_pipeline_query(
            status=result.status,
            experiment_mode=str(getattr(app.state.pipeline, "experiment_mode", "D")),
            total_latency_ms=result.total_latency_ms,
            execution_time_ms=result.execution_time_ms,
            correction_attempts=result.correction_attempts,
            validation_failed=bool(result.validation_errors),
            provider=meta.provider if meta else None,
            model=meta.model if meta else None,
            prompt_tokens=meta.prompt_tokens if meta else 0,
            completion_tokens=meta.completion_tokens if meta else 0,
            estimated_cost_usd=meta.estimated_cost_usd if meta else 0.0,
        )

        turn_idx = app.state.conversation_store.next_turn_index(conversation_id)
        app.state.conversation_store.append_turn(
            ConversationTurn(
                conversation_id=conversation_id,
                turn_index=turn_idx,
                original_question=body.question.strip(),
                rewritten_question=effective_question,
                sql=result.validated_sql or result.generated_sql,
                assumptions=result.assumptions,
                status=result.status,
                row_count=result.row_count,
                cache_hit=False,
            )
        )

        # Populate cache only for successful analytical results
        if result.status == "ok":
            app.state.query_cache.put(
                question=effective_question,
                as_of_date=result.as_of_date,
                schema_version=schema_ver,
                payload={
                    "status": result.status,
                    "assumptions": result.assumptions,
                    "sql": result.validated_sql or result.generated_sql,
                    "row_count": result.row_count,
                    "truncated": result.truncated,
                    "columns": result.columns,
                    "rows": serialized_rows,
                    "visualization": viz.model_dump() if viz is not None else None,
                    "explanation": explanation,
                },
            )

        logger.info(
            json.dumps(
                {
                    "event": "query_completed",
                    "request_id": request_id,
                    "conversation_id": conversation_id,
                    "status": result.status,
                    "cache_hit": False,
                    "row_count": result.row_count,
                    "correction_attempts": result.correction_attempts,
                    "execution_time_ms": result.execution_time_ms,
                    "total_latency_ms": result.total_latency_ms,
                }
            )
        )

        return QueryResponse(
            request_id=request_id,
            conversation_id=conversation_id,
            status=result.status,
            question=body.question.strip(),
            rewritten_question=rewritten_display,
            as_of_date=result.as_of_date,
            assumptions=result.assumptions,
            sql=result.validated_sql or result.generated_sql,
            execution_time_ms=result.execution_time_ms,
            total_latency_ms=result.total_latency_ms,
            row_count=result.row_count,
            truncated=result.truncated,
            cache_hit=False,
            columns=result.columns,
            rows=serialized_rows,
            visualization=viz,
            explanation=explanation,
            correction_attempts=result.correction_attempts,
            clarification_question=result.clarification_question,
            refusal_reason=result.refusal_reason,
            error=result.error,
        )

    @app.get("/api/v1/history", response_model=HistoryResponse)
    def get_query_history(limit: int = 20) -> HistoryResponse:
        """Return recent queries across all conversations (F-012)."""
        clamped = max(1, min(limit, 100))
        rows = app.state.conversation_store.list_recent_queries(limit=clamped)
        items = [HistoryItem(**r) for r in rows]
        return HistoryResponse(count=len(items), items=items)

    @app.get("/api/v1/conversations/{conversation_id}", response_model=ConversationDetailResponse)
    def get_conversation_detail(conversation_id: str) -> ConversationDetailResponse:
        """Return all turns for a specific conversation_id (F-011)."""
        turns = app.state.conversation_store.get_conversation(conversation_id)
        if not turns:
            raise HTTPException(
                status_code=404,
                detail=f"Conversation '{conversation_id}' not found.",
            )
        items = [
            HistoryItem(
                conversation_id=t.conversation_id,
                turn_index=t.turn_index,
                timestamp=t.timestamp or "",
                original_question=t.original_question,
                rewritten_question=t.rewritten_question,
                sql=t.sql,
                status=t.status,
                row_count=t.row_count,
                cache_hit=t.cache_hit,
            )
            for t in turns
        ]
        return ConversationDetailResponse(
            conversation_id=conversation_id,
            turn_count=len(items),
            turns=items,
        )

    @app.post("/api/v1/forecast", response_model=ForecastResponse)
    def forecast_demand(body: ForecastRequest) -> ForecastResponse:
        """Predict hourly pickup demand for a taxi zone over the next horizon_hours (§15.2)."""
        try:
            origin_dt = datetime.fromisoformat(body.origin)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid ISO-8601 origin timestamp '{body.origin}'.",
            ) from exc

        panel_df = load_zone_hourly_panel_from_duckdb(
            db_path=app.state.db_path,
            zone_ids=[body.zone_id],
        )

        model: DemandForecaster | SeasonalNaiveForecaster | None = None
        model_label = SeasonalNaiveForecaster.model_name
        if DEFAULT_MODEL_PATH.is_file():
            try:
                loaded = DemandForecaster.load(DEFAULT_MODEL_PATH)
                model = loaded
                model_label = loaded.model_name
            except Exception as exc:
                logger.warning("Could not load persisted forecast model: %s", exc)
        elif panel_df.height >= 48:
            trained = DemandForecaster().fit(panel_df)
            model = trained
            model_label = trained.model_name

        raw_preds = forecast_zone_horizon(
            history_df=panel_df,
            zone_id=body.zone_id,
            origin=origin_dt,
            horizon_hours=body.horizon_hours,
            model=model,
        )
        points = [ForecastPoint(**p) for p in raw_preds]
        return ForecastResponse(
            zone_id=body.zone_id,
            origin=origin_dt.isoformat(),
            horizon_hours=body.horizon_hours,
            model_name=model_label,
            predictions=points,
        )

    @app.get("/api/v1/anomalies", response_model=AnomaliesResponse)
    def get_anomalies(
        target_date: str | None = Query(default=None, alias="date"),
        level: Literal["zone", "borough"] = Query(default="zone"),
        method: Literal[
            "forecast_residual", "stl_robust_zscore", "isolation_forest"
        ] = Query(default="forecast_residual"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> AnomaliesResponse:
        """Detect urban mobility anomalies at (zone, hour) or (borough, day) level (§15.3)."""
        parsed_date: date | None = None
        if target_date is not None:
            try:
                parsed_date = date.fromisoformat(target_date)
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid ISO date '{target_date}'. Expected YYYY-MM-DD.",
                ) from exc

        try:
            panel_df = load_zone_hourly_panel_from_duckdb(
                db_path=app.state.db_path,
                top_n_zones=10,
            )
        except Exception as exc:
            logger.warning("DuckDB anomaly panel unavailable (%s); using synthetic fallback.", exc)
            panel_df = None
        # Fallback to deterministic synthetic panel if DB is empty or lacks history
        if panel_df is None or panel_df.is_empty() or panel_df.height < 168:
            anchor_end = (
                datetime.combine(parsed_date, datetime.max.time()).replace(
                    minute=0, second=0, microsecond=0
                )
                if parsed_date is not None
                else datetime(2024, 12, 31, 23, 0)
            )
            start_ts = anchor_end - timedelta(days=28) + timedelta(hours=1)
            panel_df = generate_synthetic_zone_hourly_panel(
                zone_ids=[132, 138, 161, 230, 237],
                num_days=28,
                start_ts=start_ts,
                seed=42,
            )

        detector_map = {
            "forecast_residual": ForecastResidualDetector(
                z_threshold=3.0, min_deviation_pct=0.25
            ),
            "stl_robust_zscore": STLRobustZScoreDetector(
                z_threshold=3.5, min_deviation_pct=0.25
            ),
            "isolation_forest": IsolationForestDetector(
                contamination=0.03, min_deviation_pct=0.25
            ),
        }
        detector = detector_map[method]
        events = load_events_calendar()
        summary = detector.detect(panel_df, level=level, events=events)

        filtered = summary.anomalies
        if parsed_date is not None:
            filtered = [a for a in filtered if a.timestamp.date() == parsed_date]

        items = [
            AnomalyItem(
                level=a.level,
                entity_id=a.entity_id,
                entity_name=a.entity_name,
                timestamp=a.timestamp.isoformat(),
                actual=a.actual,
                expected=a.expected,
                deviation_pct=a.deviation_pct,
                z_score=a.z_score,
                severity=a.severity,
                direction=a.direction,
                method=a.method,
                possible_event_context=a.possible_event_context,
            )
            for a in filtered[:limit]
        ]

        return AnomaliesResponse(
            date=parsed_date.isoformat() if parsed_date is not None else None,
            level=level,
            method=method,
            count=len(items),
            total_points_evaluated=summary.total_points_evaluated,
            anomalies=items,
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
