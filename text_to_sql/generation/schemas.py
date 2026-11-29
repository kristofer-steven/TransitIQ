"""Pydantic structured-output schemas for Text-to-SQL generation and LLM metadata."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

QueryStatus = Literal["ok", "clarification_needed", "refused"]


class GeneratedSQLPayload(BaseModel):
    """Structured JSON payload produced by the LLM for a Text-to-SQL request (§6 F-003 & F-013)."""

    status: QueryStatus = Field(
        default="ok",
        description="One of 'ok', 'clarification_needed', or 'refused'.",
    )
    sql: str | None = Field(
        default=None,
        description="Single read-only DuckDB SELECT query when status is 'ok'; otherwise null.",
    )
    referenced_tables: list[str] = Field(
        default_factory=list,
        description="List of table names referenced in the generated SQL query.",
    )
    referenced_columns: list[str] = Field(
        default_factory=list,
        description="List of table.column references used in the generated SQL query.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions applied (e.g., resolved date ranges, glossary defaults).",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Follow-up question to the user when status is 'clarification_needed'.",
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Polite explanation when status is 'refused' (missing data, out of range).",
    )

    @model_validator(mode="after")
    def _validate_status_fields(self) -> GeneratedSQLPayload:
        if self.status == "ok":
            if not self.sql or not self.sql.strip():
                raise ValueError("Field 'sql' must be a non-empty string when status is 'ok'.")
        elif self.status == "clarification_needed":
            if not self.clarification_question or not self.clarification_question.strip():
                raise ValueError(
                    "Field 'clarification_question' is required when status is "
                    "'clarification_needed'."
                )
        elif self.status == "refused":
            if not self.refusal_reason or not self.refusal_reason.strip():
                raise ValueError("Field 'refusal_reason' is required when status is 'refused'.")
        return self


class LLMCallMetadata(BaseModel):
    """Observability metadata for a single LLM invocation (§17 PRD)."""

    provider: str
    model: str
    temperature: float
    prompt_version: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class LLMGenerationResult(BaseModel):
    """Combined structured payload and telemetry returned by an LLM adapter."""

    payload: GeneratedSQLPayload
    metadata: LLMCallMetadata
    raw_response: str = ""
