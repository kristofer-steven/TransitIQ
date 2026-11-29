"""Prompt construction for full-schema and retrieval-augmented Text-to-SQL generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from data.schemas.date_resolver import (
    DEFAULT_AS_OF_DATE,
    ResolvedDateRange,
    extract_and_resolve_dates,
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
from text_to_sql.retrieval.models import FewShotExample, RetrievedContext

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT_VERSION = "v1_full_schema"
RAG_PROMPT_VERSION = "v2_rag_context"


@dataclass(frozen=True)
class BuiltPrompt:
    """Rendered prompt text along with pre-resolved date ranges and prompt version."""

    prompt_version: str
    question: str
    as_of_date: date
    prompt_text: str
    resolved_dates: list[ResolvedDateRange]
    included_tables: list[str]
    included_glossary_terms: list[str]
    retrieved_context_ids: list[str] = field(default_factory=list)


def format_schema_block(tables: list[TableCatalogEntry]) -> str:
    """Render a list of catalog table entries into a concise Markdown schema block."""
    sections: list[str] = []
    for tbl in tables:
        pk_str = ", ".join(tbl.primary_key) if tbl.primary_key else "None"
        lines = [
            f"### Table `{tbl.name}`",
            f"- **Description:** {tbl.description.strip()}",
            f"- **Grain:** {tbl.grain}",
            f"- **Primary Key:** `{pk_str}`",
            "- **Columns:**",
        ]
        for col in tbl.columns:
            null_flag = "NULL" if col.nullable else "NOT NULL"
            lines.append(
                f"  - `{col.name}` ({col.type}, {null_flag}): {col.description.strip()}"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def format_joins_block(joins: list[ForeignKeyEntry]) -> str:
    """Render foreign-key join relationships into a bulleted list."""
    if not joins:
        return "- *(No multi-table join paths required)*"
    seen: set[str] = set()
    lines: list[str] = []
    for fk in joins:
        if fk.join_condition in seen:
            continue
        seen.add(fk.join_condition)
        lines.append(f"- `{fk.join_condition}` — {fk.description.strip()}")
    return "\n".join(lines)


def format_glossary_block(terms: list[GlossaryTermEntry]) -> str:
    """Render business glossary terms into a structured Markdown list."""
    if not terms:
        return "- *(No specific glossary overrides)*"
    lines: list[str] = []
    for entry in terms:
        filter_clause = (
            f" | Required Filter: `{entry.required_filter}`"
            if entry.required_filter
            else ""
        )
        lines.append(
            f"- **`{entry.term}`**: {entry.definition.strip()} "
            f"(SQL: `{entry.sql_expression}`{filter_clause})"
        )
    return "\n".join(lines)


def format_few_shot_block(examples: list[FewShotExample]) -> str:
    """Render retrieved few-shot question/SQL examples into a Markdown reference block."""
    if not examples:
        return "- *(No few-shot examples included)*"
    blocks: list[str] = []
    for idx, ex in enumerate(examples, start=1):
        blocks.append(
            f"**Example {idx}** (`{ex.id}`):\n"
            f"- Question: {ex.question}\n"
            f"- DuckDB SQL:\n```sql\n{ex.sql}\n```"
        )
    return "\n\n".join(blocks)


def format_resolved_dates_block(resolved_dates: list[ResolvedDateRange]) -> str:
    """Render pre-resolved relative date expressions for the prompt."""
    if not resolved_dates:
        return "- *(No relative date expressions detected in the question)*"
    return "\n".join(
        f"- {item.assumption} (`{item.start_date.isoformat()}` to `{item.end_date.isoformat()}`)"
        for item in resolved_dates
    )


def load_prompt_template(prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Read a versioned prompt template file from text_to_sql/prompts/."""
    template_path = PROMPTS_DIR / f"{prompt_version}.md"
    if not template_path.is_file():
        raise FileNotFoundError(f"Prompt template not found at {template_path}")
    return template_path.read_text(encoding="utf-8")


def build_full_schema_prompt(
    question: str,
    as_of_date: date = DEFAULT_AS_OF_DATE,
    catalog: SchemaCatalog | None = None,
    glossary: BusinessGlossary | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> BuiltPrompt:
    """Construct the Experiment A full-schema prompt for a user question."""
    cat = catalog or load_catalog()
    gloss = glossary or load_glossary()

    allowlisted_tables = [t for t in cat.tables if t.allow_query]
    all_joins = [fk for t in allowlisted_tables for fk in t.foreign_keys]
    resolved_dates = extract_and_resolve_dates(question, as_of_date=as_of_date)

    template = load_prompt_template(prompt_version)
    rendered = template.format(
        as_of_date=as_of_date.isoformat(),
        start_date=cat.temporal_coverage.start_date,
        end_date=cat.temporal_coverage.end_date,
        resolved_dates_block=format_resolved_dates_block(resolved_dates),
        schema_block=format_schema_block(allowlisted_tables),
        joins_block=format_joins_block(all_joins),
        glossary_block=format_glossary_block(gloss.terms),
        question=question.strip(),
    )

    table_names = [t.name for t in allowlisted_tables]
    term_names = [term.term for term in gloss.terms]
    ctx_ids = [*(f"schema:{t}" for t in table_names), *(f"glossary:{g}" for g in term_names)]

    return BuiltPrompt(
        prompt_version=prompt_version,
        question=question.strip(),
        as_of_date=as_of_date,
        prompt_text=rendered,
        resolved_dates=resolved_dates,
        included_tables=table_names,
        included_glossary_terms=term_names,
        retrieved_context_ids=ctx_ids,
    )


def build_rag_prompt(
    question: str,
    retrieved_context: RetrievedContext,
    as_of_date: date = DEFAULT_AS_OF_DATE,
    catalog: SchemaCatalog | None = None,
    prompt_version: str = RAG_PROMPT_VERSION,
) -> BuiltPrompt:
    """Construct the Experiment B (schema RAG) or Experiment C (full RAG) prompt."""
    cat = catalog or load_catalog()
    resolved_dates = extract_and_resolve_dates(question, as_of_date=as_of_date)

    template = load_prompt_template(prompt_version)
    rendered = template.format(
        as_of_date=as_of_date.isoformat(),
        start_date=cat.temporal_coverage.start_date,
        end_date=cat.temporal_coverage.end_date,
        resolved_dates_block=format_resolved_dates_block(resolved_dates),
        schema_block=format_schema_block(retrieved_context.tables),
        joins_block=format_joins_block(retrieved_context.joins),
        glossary_block=format_glossary_block(retrieved_context.glossary_terms),
        few_shot_block=format_few_shot_block(retrieved_context.few_shot_examples),
        question=question.strip(),
    )

    return BuiltPrompt(
        prompt_version=prompt_version,
        question=question.strip(),
        as_of_date=as_of_date,
        prompt_text=rendered,
        resolved_dates=resolved_dates,
        included_tables=retrieved_context.table_names(),
        included_glossary_terms=retrieved_context.glossary_term_names(),
        retrieved_context_ids=list(retrieved_context.retrieved_context_ids),
    )
