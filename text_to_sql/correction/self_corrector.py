"""SQL Self-Correction loop (MVP basic F-005 & V2 advanced targeted re-retrieval + plausibility)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data.db import execute_readonly_query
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
from text_to_sql.correction.error_parser import parse_error_and_suggest_context
from text_to_sql.correction.plausibility import check_result_plausibility
from text_to_sql.generation.llm_adapter import BaseLLMAdapter
from text_to_sql.generation.prompt_builder import (
    format_glossary_block,
    format_joins_block,
    format_schema_block,
    load_prompt_template,
)
from text_to_sql.generation.schemas import LLMCallMetadata
from text_to_sql.validation.sql_validator import SQLValidator

SELF_CORRECTION_PROMPT_VERSION = "v1_self_correction"
ADVANCED_CORRECTION_PROMPT_VERSION = "v2_advanced_correction"


@dataclass(frozen=True)
class SQLAttemptRecord:
    """Telemetry record for a single SQL generation or correction attempt."""

    attempt: int
    generated_sql: str | None
    validated_sql: str | None
    validation_errors: list[str] = field(default_factory=list)
    execution_error: str | None = None
    plausibility_warnings: list[str] = field(default_factory=list)
    succeeded: bool = False


@dataclass(frozen=True)
class SelfCorrectionResult:
    """Final outcome of validating, executing, and optionally self-correcting a SQL query."""

    succeeded: bool
    final_generated_sql: str | None
    final_validated_sql: str | None
    validation_errors: list[str] = field(default_factory=list)
    execution_error: str | None = None
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    row_count: int = 0
    execution_time_ms: float = 0.0
    correction_attempts: int = 0
    attempts: list[SQLAttemptRecord] = field(default_factory=list)
    extra_assumptions: list[str] = field(default_factory=list)
    extra_llm_metadata: list[LLMCallMetadata] = field(default_factory=list)


def build_self_correction_prompt(
    question: str,
    failed_sql: str,
    error_message: str,
    attempt_number: int,
    tables: list[TableCatalogEntry],
    joins: list[ForeignKeyEntry],
    glossary_terms: list[GlossaryTermEntry],
    prompt_version: str = SELF_CORRECTION_PROMPT_VERSION,
    targeted_hints: list[str] | None = None,
) -> str:
    """Render either the v1 basic or v2 advanced self-correction prompt."""
    template = load_prompt_template(prompt_version)
    if prompt_version == ADVANCED_CORRECTION_PROMPT_VERSION:
        hints_block = (
            "\n".join(f"- {h}" for h in targeted_hints)
            if targeted_hints
            else "- *(No additional schema hints extracted)*"
        )
        return template.format(
            question=question.strip(),
            attempt_number=attempt_number,
            failed_sql=failed_sql.strip(),
            error_message=error_message.strip(),
            targeted_hints_block=hints_block,
            schema_block=format_schema_block(tables),
            joins_block=format_joins_block(joins),
            glossary_block=format_glossary_block(glossary_terms),
        )

    return template.format(
        question=question.strip(),
        attempt_number=attempt_number,
        failed_sql=failed_sql.strip(),
        error_message=error_message.strip(),
        schema_block=format_schema_block(tables),
        joins_block=format_joins_block(joins),
        glossary_block=format_glossary_block(glossary_terms),
    )


class SQLSelfCorrector:
    """Validates, executes, and repairs failing or implausible SQL up to `max_attempts` retries."""

    def __init__(
        self,
        llm_adapter: BaseLLMAdapter,
        validator: SQLValidator,
        catalog: SchemaCatalog | None = None,
        glossary: BusinessGlossary | None = None,
        cfg: TextToSQLSettings = t2s_settings,
    ) -> None:
        self.llm_adapter = llm_adapter
        self.validator = validator
        self.catalog = catalog or load_catalog()
        self.glossary = glossary or load_glossary()
        self.cfg = cfg

    def validate_and_execute_with_correction(
        self,
        question: str,
        initial_sql: str | None,
        context_tables: list[TableCatalogEntry],
        context_joins: list[ForeignKeyEntry],
        context_glossary: list[GlossaryTermEntry],
        execute_db: bool = True,
        db_path: Path | None = None,
        max_attempts: int | None = None,
        enable_advanced_correction: bool = False,
    ) -> SelfCorrectionResult:
        """Run validation + DuckDB execution + optional V2 targeted re-retrieval & plausibility."""
        retry_limit = (
            max_attempts if max_attempts is not None else self.cfg.max_correction_attempts
        )
        current_sql = initial_sql
        active_tables = list(context_tables)
        active_joins = list(context_joins)

        attempts: list[SQLAttemptRecord] = []
        extra_assumptions: list[str] = []
        extra_metadata: list[LLMCallMetadata] = []
        plausibility_retries_used = 0

        last_val_errors: list[str] = []
        last_exec_error: str | None = None
        last_ref_tables: list[str] = []
        last_ref_cols: list[str] = []
        last_validated_sql: str | None = None

        for attempt_idx in range(retry_limit + 1):
            val_res = self.validator.validate(current_sql)
            last_ref_tables = val_res.referenced_tables
            last_ref_cols = val_res.referenced_columns
            targeted_hints: list[str] = []

            if not val_res.is_valid or val_res.validated_sql is None:
                last_val_errors = val_res.errors
                last_exec_error = None
                last_validated_sql = None
                error_feedback = "SQL Validation Error: " + "; ".join(val_res.errors)
                attempts.append(
                    SQLAttemptRecord(
                        attempt=attempt_idx,
                        generated_sql=current_sql,
                        validated_sql=None,
                        validation_errors=val_res.errors,
                        succeeded=False,
                    )
                )
            else:
                last_val_errors = []
                last_validated_sql = val_res.validated_sql

                if not execute_db:
                    attempts.append(
                        SQLAttemptRecord(
                            attempt=attempt_idx,
                            generated_sql=current_sql,
                            validated_sql=val_res.validated_sql,
                            succeeded=True,
                        )
                    )
                    return SelfCorrectionResult(
                        succeeded=True,
                        final_generated_sql=current_sql,
                        final_validated_sql=val_res.validated_sql,
                        referenced_tables=val_res.referenced_tables,
                        referenced_columns=val_res.referenced_columns,
                        correction_attempts=attempt_idx,
                        attempts=attempts,
                        extra_assumptions=extra_assumptions,
                        extra_llm_metadata=extra_metadata,
                    )

                try:
                    db_res = execute_readonly_query(
                        sql=val_res.validated_sql,
                        db_path=db_path,
                        timeout_seconds=self.cfg.query_timeout_seconds,
                    )

                    # V2 Advanced Self-Correction: Plausibility & Empty-Result Check
                    if (
                        enable_advanced_correction
                        and attempt_idx < retry_limit
                        and plausibility_retries_used < 1
                    ):
                        plaus = check_result_plausibility(
                            sql=val_res.validated_sql,
                            columns=db_res.columns,
                            rows=db_res.rows,
                        )
                        if not plaus.is_plausible:
                            plausibility_retries_used += 1
                            error_feedback = plaus.feedback_message
                            attempts.append(
                                SQLAttemptRecord(
                                    attempt=attempt_idx,
                                    generated_sql=current_sql,
                                    validated_sql=val_res.validated_sql,
                                    plausibility_warnings=plaus.warnings,
                                    succeeded=False,
                                )
                            )
                            # Fall through to LLM correction retry below
                            correction_prompt = build_self_correction_prompt(
                                question=question,
                                failed_sql=current_sql or "",
                                error_message=error_feedback,
                                attempt_number=attempt_idx + 1,
                                tables=active_tables,
                                joins=active_joins,
                                glossary_terms=context_glossary,
                                prompt_version=ADVANCED_CORRECTION_PROMPT_VERSION,
                                targeted_hints=plaus.warnings,
                            )
                            gen_res = self.llm_adapter.generate(
                                prompt=correction_prompt,
                                prompt_version=ADVANCED_CORRECTION_PROMPT_VERSION,
                            )
                            extra_metadata.append(gen_res.metadata)
                            for a in gen_res.payload.assumptions:
                                if a not in extra_assumptions:
                                    extra_assumptions.append(a)
                            if gen_res.payload.status == "ok" and gen_res.payload.sql:
                                current_sql = gen_res.payload.sql
                                continue

                    attempts.append(
                        SQLAttemptRecord(
                            attempt=attempt_idx,
                            generated_sql=current_sql,
                            validated_sql=val_res.validated_sql,
                            succeeded=True,
                        )
                    )
                    return SelfCorrectionResult(
                        succeeded=True,
                        final_generated_sql=current_sql,
                        final_validated_sql=val_res.validated_sql,
                        referenced_tables=val_res.referenced_tables,
                        referenced_columns=val_res.referenced_columns,
                        columns=db_res.columns,
                        rows=db_res.rows,
                        row_count=db_res.row_count,
                        execution_time_ms=db_res.execution_time_ms,
                        correction_attempts=attempt_idx,
                        attempts=attempts,
                        extra_assumptions=extra_assumptions,
                        extra_llm_metadata=extra_metadata,
                    )
                except Exception as exc:
                    last_exec_error = str(exc)
                    error_feedback = f"DuckDB Execution Error: {exc}"
                    attempts.append(
                        SQLAttemptRecord(
                            attempt=attempt_idx,
                            generated_sql=current_sql,
                            validated_sql=val_res.validated_sql,
                            execution_error=str(exc),
                            succeeded=False,
                        )
                    )

            if attempt_idx >= retry_limit:
                break

            prompt_ver = SELF_CORRECTION_PROMPT_VERSION
            if enable_advanced_correction:
                prompt_ver = ADVANCED_CORRECTION_PROMPT_VERSION
                re_ret = parse_error_and_suggest_context(
                    error_message=error_feedback,
                    current_tables=active_tables,
                    catalog=self.catalog,
                )
                targeted_hints = re_ret.suggested_hints
                if re_ret.expanded_tables:
                    active_tables = re_ret.expanded_tables
                    active_joins = re_ret.expanded_joins

            correction_prompt = build_self_correction_prompt(
                question=question,
                failed_sql=current_sql or "",
                error_message=error_feedback,
                attempt_number=attempt_idx + 1,
                tables=active_tables,
                joins=active_joins,
                glossary_terms=context_glossary,
                prompt_version=prompt_ver,
                targeted_hints=targeted_hints,
            )

            try:
                gen_res = self.llm_adapter.generate(
                    prompt=correction_prompt,
                    prompt_version=prompt_ver,
                )
                extra_metadata.append(gen_res.metadata)
                for a in gen_res.payload.assumptions:
                    if a not in extra_assumptions:
                        extra_assumptions.append(a)
                if gen_res.payload.status == "ok" and gen_res.payload.sql:
                    current_sql = gen_res.payload.sql
                else:
                    last_exec_error = (
                        f"Self-correction attempt {attempt_idx + 1} did not return executable SQL."
                    )
                    break
            except Exception as exc:
                last_exec_error = f"Self-correction LLM error: {exc}"
                break

        return SelfCorrectionResult(
            succeeded=False,
            final_generated_sql=current_sql,
            final_validated_sql=last_validated_sql,
            validation_errors=last_val_errors,
            execution_error=last_exec_error,
            referenced_tables=last_ref_tables,
            referenced_columns=last_ref_cols,
            correction_attempts=max(len(attempts) - 1, 0),
            attempts=attempts,
            extra_assumptions=extra_assumptions,
            extra_llm_metadata=extra_metadata,
        )
