"""Pydantic request and response schemas for the TransitIQ REST API (§15 PRD)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

APIQueryStatus = Literal["ok", "clarification_needed", "refused", "error"]
VisualizationType = Literal["metric", "line", "bar", "histogram", "scatter", "choropleth", "table"]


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
    """Response body for POST /api/v1/query (§15.1 PRD + V2 conversational & caching)."""

    request_id: str
    conversation_id: str = ""
    status: APIQueryStatus
    question: str
    rewritten_question: str | None = None
    as_of_date: str
    assumptions: list[str] = Field(default_factory=list)
    sql: str | None = None
    execution_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    row_count: int = 0
    truncated: bool = False
    cache_hit: bool = False
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    visualization: VisualizationSpec | None = None
    explanation: str = ""
    correction_attempts: int = 0
    clarification_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None


class HistoryItem(BaseModel):
    """Single item in the global Query History list (F-012)."""

    conversation_id: str
    turn_index: int
    timestamp: str
    original_question: str
    rewritten_question: str
    sql: str | None = None
    status: str
    row_count: int = 0
    cache_hit: bool = False


class HistoryResponse(BaseModel):
    """Response body for GET /api/v1/history (F-012)."""

    count: int
    items: list[HistoryItem]


class ConversationDetailResponse(BaseModel):
    """Response body for GET /api/v1/conversations/{conversation_id} (F-011)."""

    conversation_id: str
    turn_count: int
    turns: list[HistoryItem]


class ForecastRequest(BaseModel):
    """Request body for POST /api/v1/forecast (§15.2 PRD)."""

    zone_id: int = Field(..., ge=1, le=265, description="NYC TLC Taxi Zone ID (1-265).")
    origin: str = Field(
        default="2024-12-31T00:00:00",
        description="ISO-8601 forecast origin timestamp.",
    )
    horizon_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description="Number of future hours to predict (1-168).",
    )


class ForecastPoint(BaseModel):
    """A single hourly demand prediction point."""

    hour_ts: str
    predicted_trips: float


class ForecastResponse(BaseModel):
    """Response body for POST /api/v1/forecast (§15.2 PRD)."""

    model_config = ConfigDict(protected_namespaces=())

    zone_id: int
    origin: str
    horizon_hours: int
    model_name: str
    predictions: list[ForecastPoint]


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


class AnomalyItem(BaseModel):
    """Single detected urban mobility anomaly (§15.3 PRD)."""

    level: Literal["zone", "borough"]
    entity_id: str
    entity_name: str
    timestamp: str
    actual: float
    expected: float
    deviation_pct: float
    z_score: float
    severity: Literal["low", "medium", "high", "critical"]
    direction: Literal["drop", "spike"]
    method: str
    possible_event_context: str | None = None


class AnomaliesResponse(BaseModel):
    """Response body for GET /api/v1/anomalies (§15.3 PRD)."""

    date: str | None = None
    level: Literal["zone", "borough"]
    method: str
    count: int
    total_points_evaluated: int
    anomalies: list[AnomalyItem] = Field(default_factory=list)
