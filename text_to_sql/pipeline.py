"""End-to-end Baseline Text-to-SQL execution pipeline (Experiment A: LLM + Full Schema)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from data.db import execute_readonly_query
from data.schemas.date_resolver import (
    DEFAULT_AS_OF_DATE,
    find_out_of_range_years,
)
from data.schemas.loader import (
    BusinessGlossary,
    SchemaCatalog,
    load_catalog,
    load_glossary,
)
from text_to_sql.config import TextToSQLSettings, t2s_settings
from text_to_sql.generation.llm_adapter import BaseLLMAdapter, create_llm_adapter
from text_to_sql.generation.prompt_builder import build_full_schema_prompt
from text_to_sql.generation.schemas import LLMCallMetadata
from text_to_sql.validation.sql_validator import SQLValidator

PipelineStatus = Literal["ok", "clarification_needed", "refused", "error"]


@dataclass(frozen=True)
class PipelineExecutionResult:
    """Complete result and telemetry for a single natural-language query execution."""

    question: str
    as_of_date: str
    status: PipelineStatus
    assumptions: list[str] = field(default_factory=list)
    generated_sql: str | None = None
    validated_sql: str | None = None
    validation_errors: list[str] = field(default_factory=list)
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    clarification_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None
    execution_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    llm_metadata: LLMCallMetadata | None = None


class BaselineTextToSQLPipeline:
    """Baseline full-schema Text-to-SQL pipeline (Prompt -> LLM -> AST Validator -> DuckDB)."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter | None = None,
        validator: SQLValidator | None = None,
        catalog: SchemaCatalog | None = None,
        glossary: BusinessGlossary | None = None,
        db_path: Path | None = None,
        as_of_date: date = DEFAULT_AS_OF_DATE,
        cfg: TextToSQLSettings = t2s_settings,
    ) -> None:
        self.cfg = cfg
        self.catalog = catalog or load_catalog()
        self.glossary = glossary or load_glossary()
        self.llm_adapter = llm_adapter or create_llm_adapter(cfg=cfg)
        self.validator = validator or SQLValidator(catalog=self.catalog, cfg=cfg)
        self.db_path = db_path
        self.as_of_date = as_of_date

    def run(
        self,
        question: str,
        execute_db: bool = True,
    ) -> PipelineExecutionResult:
        """Process a natural-language question through generation, validation, and execution."""
        start_ns = time.perf_counter_ns()
        cleaned_question = question.strip()

        if not cleaned_question:
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="clarification_needed",
                clarification_question="Please enter a non-empty urban mobility question.",
                total_latency_ms=0.0,
            )

        # Deterministic pre-check for explicit years outside dataset temporal scope (2023-2024)
        out_of_range = find_out_of_range_years(cleaned_question)
        if out_of_range:
            years_str = ", ".join(str(y) for y in out_of_range)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="refused",
                refusal_reason=(
                    f"Requested year(s) [{years_str}] are outside the dataset temporal coverage "
                    f"({self.catalog.temporal_coverage.start_date} through "
                    f"{self.catalog.temporal_coverage.end_date})."
                ),
                total_latency_ms=round(elapsed_ms, 2),
            )

        built_prompt = build_full_schema_prompt(
            question=cleaned_question,
            as_of_date=self.as_of_date,
            catalog=self.catalog,
            glossary=self.glossary,
            prompt_version=self.cfg.prompt_version,
        )

        try:
            gen_res = self.llm_adapter.generate(
                prompt=built_prompt.prompt_text,
                prompt_version=built_prompt.prompt_version,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="error",
                error=f"LLM generation error: {exc}",
                total_latency_ms=round(elapsed_ms, 2),
            )

        payload = gen_res.payload
        merged_assumptions: list[str] = []
        for rd in built_prompt.resolved_dates:
            if rd.assumption not in merged_assumptions:
                merged_assumptions.append(rd.assumption)
        for item in payload.assumptions:
            if item not in merged_assumptions:
                merged_assumptions.append(item)

        if payload.status in ("clarification_needed", "refused"):
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status=payload.status,
                assumptions=merged_assumptions,
                clarification_question=payload.clarification_question,
                refusal_reason=payload.refusal_reason,
                total_latency_ms=round(elapsed_ms, 2),
                llm_metadata=gen_res.metadata,
            )

        val_res = self.validator.validate(payload.sql)
        if not val_res.is_valid or val_res.validated_sql is None:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="error",
                assumptions=merged_assumptions,
                generated_sql=payload.sql,
                validated_sql=None,
                validation_errors=val_res.errors,
                referenced_tables=val_res.referenced_tables,
                referenced_columns=val_res.referenced_columns,
                error="SQL validation failed: " + "; ".join(val_res.errors),
                total_latency_ms=round(elapsed_ms, 2),
                llm_metadata=gen_res.metadata,
            )

        if not execute_db:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="ok",
                assumptions=merged_assumptions,
                generated_sql=payload.sql,
                validated_sql=val_res.validated_sql,
                referenced_tables=val_res.referenced_tables,
                referenced_columns=val_res.referenced_columns,
                total_latency_ms=round(elapsed_ms, 2),
                llm_metadata=gen_res.metadata,
            )

        try:
            db_res = execute_readonly_query(
                sql=val_res.validated_sql,
                db_path=self.db_path,
                timeout_seconds=self.cfg.query_timeout_seconds,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="error",
                assumptions=merged_assumptions,
                generated_sql=payload.sql,
                validated_sql=val_res.validated_sql,
                referenced_tables=val_res.referenced_tables,
                referenced_columns=val_res.referenced_columns,
                error=f"DuckDB execution error: {exc}",
                total_latency_ms=round(elapsed_ms, 2),
                llm_metadata=gen_res.metadata,
            )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        truncated = db_res.row_count >= self.cfg.max_row_limit

        return PipelineExecutionResult(
            question=cleaned_question,
            as_of_date=self.as_of_date.isoformat(),
            status="ok",
            assumptions=merged_assumptions,
            generated_sql=payload.sql,
            validated_sql=val_res.validated_sql,
            referenced_tables=val_res.referenced_tables,
            referenced_columns=val_res.referenced_columns,
            columns=db_res.columns,
            rows=db_res.rows,
            row_count=db_res.row_count,
            truncated=truncated,
            execution_time_ms=db_res.execution_time_ms,
            total_latency_ms=round(elapsed_ms, 2),
            llm_metadata=gen_res.metadata,
        )
