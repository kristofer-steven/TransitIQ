"""Pydantic request and response schemas for the TransitIQ REST API (§15 PRD)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

APIQueryStatus = Literal["ok", "clarification_needed", "refused", "error"]
VisualizationType = Literal["metric", "line", "bar", "histogram", "table"]


class QueryRequest(BaseModel):
    """Request body for POST /api/v1/query (§15.1 PRD)."""

    question: str = Field(..., min_length=1, max_length=2000, description="Natural-language query.")
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation ID for multi-turn context (V2).",
    )


class VisualizationSpec(BaseModel):
    """Automatic chart specification returned alongside query results (§6 F-007 & §15.1)."""

    type: VisualizationType
    x: str | None = None
    y: str | None = None
    title: str = ""
    metric_label: str | None = None
    metric_value: Any = None


class QueryResponse(BaseModel):
    """Response body for POST /api/v1/query (§15.1 PRD)."""

    request_id: str
    status: APIQueryStatus
    question: str
    as_of_date: str
    assumptions: list[str] = Field(default_factory=list)
    sql: str | None = None
    execution_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    row_count: int = 0
    truncated: bool = False
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    visualization: VisualizationSpec | None = None
    explanation: str = ""
    correction_attempts: int = 0
    clarification_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    """Response body for GET /api/v1/health (§15.4 PRD)."""

    status: Literal["ok", "degraded"]
    duckdb_connected: bool
    duckdb_path: str
    fact_trips_count: int | None = None
    version: str = "0.1.0"


class TraceSummaryItem(BaseModel):
    """Compact observability trace summary for GET /api/v1/traces."""

    request_id: str
    timestamp: str
    user_question: str
    status: str
    model: str | None = None
    prompt_version: str | None = None
    correction_attempts: int = 0
    execution_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    rows_returned: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None


class TracesResponse(BaseModel):
    """Response body for GET /api/v1/traces."""

    count: int
    traces: list[TraceSummaryItem]
