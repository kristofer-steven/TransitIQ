"""End-to-end Text-to-SQL pipeline supporting Experiments A, B, C, and D (§6, §9, §10, §12)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from data.schemas.date_resolver import (
    DEFAULT_AS_OF_DATE,
    find_out_of_range_years,
)
from data.schemas.loader import (
    BusinessGlossary,
    ForeignKeyEntry,
    GlossaryTermEntry,
    SchemaCatalog,
    TableCatalogEntry,
    load_catalog,
    load_glossary,
)
from text_to_sql.config import TextToSQLSettings, t2s_settings
from text_to_sql.correction.self_corrector import SQLAttemptRecord, SQLSelfCorrector
from text_to_sql.generation.llm_adapter import BaseLLMAdapter, create_llm_adapter
from text_to_sql.generation.prompt_builder import (
    RAG_PROMPT_VERSION,
    BuiltPrompt,
    build_full_schema_prompt,
    build_rag_prompt,
)
from text_to_sql.generation.query_guard import evaluate_query_guard
from text_to_sql.generation.schemas import LLMCallMetadata
from text_to_sql.retrieval.retriever import ContextRetriever
from text_to_sql.validation.sql_validator import SQLValidator

PipelineStatus = Literal["ok", "clarification_needed", "refused", "error"]
ExperimentMode = Literal["A", "B", "C", "D", "E"]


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
    prompt_tables: list[str] = field(default_factory=list)
    retrieved_context_ids: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    clarification_question: str | None = None
    refusal_reason: str | None = None
    error: str | None = None
    execution_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    correction_attempts: int = 0
    sql_attempts: list[SQLAttemptRecord] = field(default_factory=list)
    llm_metadata: LLMCallMetadata | None = None


def _aggregate_llm_metadata(
    initial: LLMCallMetadata,
    extras: list[LLMCallMetadata],
) -> LLMCallMetadata:
    """Combine token usage, latency, and cost across initial + self-correction LLM calls."""
    if not extras:
        return initial
    return LLMCallMetadata(
        provider=initial.provider,
        model=initial.model,
        temperature=initial.temperature,
        prompt_version=initial.prompt_version,
        prompt_tokens=initial.prompt_tokens + sum(m.prompt_tokens for m in extras),
        completion_tokens=initial.completion_tokens + sum(m.completion_tokens for m in extras),
        total_tokens=initial.total_tokens + sum(m.total_tokens for m in extras),
        latency_ms=round(initial.latency_ms + sum(m.latency_ms for m in extras), 2),
        estimated_cost_usd=round(
            initial.estimated_cost_usd + sum(m.estimated_cost_usd for m in extras),
            6,
        ),
    )


class BaselineTextToSQLPipeline:
    """Text-to-SQL pipeline supporting Experiments A, B, C, and D (with Self-Correction & Guard)."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter | None = None,
        validator: SQLValidator | None = None,
        retriever: ContextRetriever | None = None,
        experiment_mode: ExperimentMode = "A",
        enable_query_guard: bool | None = None,
        max_correction_attempts: int | None = None,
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
        self.experiment_mode: ExperimentMode = experiment_mode
        self.enable_query_guard = (
            enable_query_guard
            if enable_query_guard is not None
            else (experiment_mode in ("D", "E"))
        )
        self.enable_advanced_correction = experiment_mode == "E"
        self.max_correction_attempts = (
            max_correction_attempts
            if max_correction_attempts is not None
            else (cfg.max_correction_attempts if experiment_mode in ("D", "E") else 0)
        )
        self.retriever = (
            retriever
            if retriever is not None
            else (
                ContextRetriever(catalog=self.catalog, glossary=self.glossary)
                if experiment_mode in ("B", "C", "D", "E")
                else None
            )
        )
        self.self_corrector = SQLSelfCorrector(
            llm_adapter=self.llm_adapter,
            validator=self.validator,
            catalog=self.catalog,
            glossary=self.glossary,
            cfg=cfg,
        )
        self.db_path = db_path
        self.as_of_date = as_of_date

    def _build_prompt_and_context(
        self,
        cleaned_question: str,
    ) -> tuple[
        BuiltPrompt,
        list[TableCatalogEntry],
        list[ForeignKeyEntry],
        list[GlossaryTermEntry],
    ]:
        """Build the prompt and return the active schema/join/glossary context for this mode."""
        if self.experiment_mode == "A":
            built = build_full_schema_prompt(
                question=cleaned_question,
                as_of_date=self.as_of_date,
                catalog=self.catalog,
                glossary=self.glossary,
                prompt_version=self.cfg.prompt_version,
            )
            allow_tables = [t for t in self.catalog.tables if t.allow_query]
            all_joins = [fk for t in allow_tables for fk in t.foreign_keys]
            return built, allow_tables, all_joins, list(self.glossary.terms)

        if self.retriever is None:
            self.retriever = ContextRetriever(catalog=self.catalog, glossary=self.glossary)

        if self.experiment_mode == "B":
            ctx = self.retriever.retrieve(
                cleaned_question,
                include_glossary=False,
                include_few_shot=False,
            )
        else:
            # Experiment C & D: Full RAG (Schema + Glossary + Few-Shot SQL examples)
            ctx = self.retriever.retrieve(
                cleaned_question,
                include_glossary=True,
                include_few_shot=True,
            )

        built = build_rag_prompt(
            question=cleaned_question,
            retrieved_context=ctx,
            as_of_date=self.as_of_date,
            catalog=self.catalog,
            prompt_version=RAG_PROMPT_VERSION,
        )
        return built, ctx.tables, ctx.joins, ctx.glossary_terms

    def run(
        self,
        question: str,
        execute_db: bool = True,
    ) -> PipelineExecutionResult:
        """Process a question through guard, retrieval, generation, validation, correction & DB."""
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

        # Pre-generation Query Understanding & Clarification/Refusal Guard (F-013)
        if self.enable_query_guard:
            guard_res = evaluate_query_guard(cleaned_question)
            if guard_res.status != "pass":
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                return PipelineExecutionResult(
                    question=cleaned_question,
                    as_of_date=self.as_of_date.isoformat(),
                    status=guard_res.status,
                    clarification_question=guard_res.clarification_question,
                    refusal_reason=guard_res.refusal_reason,
                    total_latency_ms=round(elapsed_ms, 2),
                )
        else:
            out_of_range = find_out_of_range_years(cleaned_question)
            if out_of_range:
                years_str = ", ".join(str(y) for y in out_of_range)
                elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
                return PipelineExecutionResult(
                    question=cleaned_question,
                    as_of_date=self.as_of_date.isoformat(),
                    status="refused",
                    refusal_reason=(
                        f"Requested year(s) [{years_str}] are outside the dataset temporal "
                        f"coverage ({self.catalog.temporal_coverage.start_date} through "
                        f"{self.catalog.temporal_coverage.end_date})."
                    ),
                    total_latency_ms=round(elapsed_ms, 2),
                )

        built_prompt, ctx_tables, ctx_joins, ctx_glossary = self._build_prompt_and_context(
            cleaned_question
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
                prompt_tables=built_prompt.included_tables,
                retrieved_context_ids=built_prompt.retrieved_context_ids,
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
                prompt_tables=built_prompt.included_tables,
                retrieved_context_ids=built_prompt.retrieved_context_ids,
                clarification_question=payload.clarification_question,
                refusal_reason=payload.refusal_reason,
                total_latency_ms=round(elapsed_ms, 2),
                llm_metadata=gen_res.metadata,
            )

        sc_res = self.self_corrector.validate_and_execute_with_correction(
            question=cleaned_question,
            initial_sql=payload.sql,
            context_tables=ctx_tables,
            context_joins=ctx_joins,
            context_glossary=ctx_glossary,
            execute_db=execute_db,
            db_path=self.db_path,
            max_attempts=self.max_correction_attempts,
            enable_advanced_correction=self.enable_advanced_correction,
        )

        for extra_a in sc_res.extra_assumptions:
            if extra_a not in merged_assumptions:
                merged_assumptions.append(extra_a)

        combined_metadata = _aggregate_llm_metadata(gen_res.metadata, sc_res.extra_llm_metadata)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        if not sc_res.succeeded:
            err_msg = (
                "SQL validation failed: " + "; ".join(sc_res.validation_errors)
                if sc_res.validation_errors
                else f"DuckDB execution error: {sc_res.execution_error}"
            )
            return PipelineExecutionResult(
                question=cleaned_question,
                as_of_date=self.as_of_date.isoformat(),
                status="error",
                assumptions=merged_assumptions,
                generated_sql=sc_res.final_generated_sql,
                validated_sql=sc_res.final_validated_sql,
                validation_errors=sc_res.validation_errors,
                referenced_tables=sc_res.referenced_tables,
                referenced_columns=sc_res.referenced_columns,
                prompt_tables=built_prompt.included_tables,
                retrieved_context_ids=built_prompt.retrieved_context_ids,
                error=err_msg,
                total_latency_ms=round(elapsed_ms, 2),
                correction_attempts=sc_res.correction_attempts,
                sql_attempts=sc_res.attempts,
                llm_metadata=combined_metadata,
            )

        truncated = sc_res.row_count >= self.cfg.max_row_limit
        return PipelineExecutionResult(
            question=cleaned_question,
            as_of_date=self.as_of_date.isoformat(),
            status="ok",
            assumptions=merged_assumptions,
            generated_sql=sc_res.final_generated_sql,
            validated_sql=sc_res.final_validated_sql,
            referenced_tables=sc_res.referenced_tables,
            referenced_columns=sc_res.referenced_columns,
            prompt_tables=built_prompt.included_tables,
            retrieved_context_ids=built_prompt.retrieved_context_ids,
            columns=sc_res.columns,
            rows=sc_res.rows,
            row_count=sc_res.row_count,
            truncated=truncated,
            execution_time_ms=sc_res.execution_time_ms,
            total_latency_ms=round(elapsed_ms, 2),
            correction_attempts=sc_res.correction_attempts,
            sql_attempts=sc_res.attempts,
            llm_metadata=combined_metadata,
        )
