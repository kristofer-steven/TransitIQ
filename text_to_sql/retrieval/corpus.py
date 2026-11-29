"""Builders for the three retrieval corpora: Schema, Glossary, and Few-Shot SQL (§10 PRD)."""

from __future__ import annotations

from pathlib import Path

from data.schemas.loader import (
    BusinessGlossary,
    SchemaCatalog,
    load_catalog,
    load_glossary,
)
from evaluation.benchmark.generate_v0 import (
    DEFAULT_BENCHMARK_V0_DIR,
    build_benchmark_v0,
)
from evaluation.benchmark.schemas import BenchmarkItem, load_benchmark_dataset
from text_to_sql.retrieval.models import RetrievalDocument

DEFAULT_FEW_SHOT_PATH = DEFAULT_BENCHMARK_V0_DIR / "few_shot.json"

TABLE_SEMANTIC_TRIGGERS: dict[str, str] = {
    "fact_trips": (
        "taxi trip trips ride rides yellow green pickup dropoff distance miles duration minutes "
        "fare base fare tip tips tip rate tolls congestion surcharge airport fee passenger "
        "passengers revenue total amount speed mph morning peak evening peak night"
    ),
    "dim_zone": (
        "zone zones borough boroughs area areas location locations neighborhood pickup zone "
        "dropoff zone manhattan brooklyn queens bronx staten island ewr service zone "
        "yellow zone boro zone airports jfk laguardia newark midtown upper east side "
        "penn station times square origin destination intra-borough"
    ),
    "dim_date": (
        "date calendar weekday weekdays weekend weekends workday business day "
        "monday tuesday wednesday thursday friday saturday sunday day of week "
        "holiday holidays federal holiday year month"
    ),
    "dim_payment_type": (
        "payment type payment types payment method payment methods credit card cash "
        "no charge dispute unknown voided flex fare paid"
    ),
    "dim_rate_code": (
        "rate code rate codes tariff standard rate jfk newark nassau westchester "
        "negotiated fare group ride"
    ),
    "dim_vendor": (
        "vendor vendors technologyvendor provider creative mobile technologies "
        "curb mobility verifone myle helix"
    ),
    "weather_daily": (
        "weather rain rainy dry precipitation inches snow snowfall snowy temperature "
        "minimum temperature maximum temperature cold hot freezing degrees fahrenheit "
        "tmax tmin central park noaa"
    ),
    "agg_zone_hourly_demand": (
        "hourly demand table hourly summary pre-aggregated zone-hour zone-hours "
        "pickups dropoffs hourly pickup"
    ),
    "trips_quarantine": (
        "quarantine quarantined rejected rejection reason data quality invalid distance "
        "negative amount excessive duration out of month duplicate timestamp audit"
    ),
}


def build_schema_corpus(catalog: SchemaCatalog | None = None) -> list[RetrievalDocument]:
    """Build indexable schema documents for all allowlisted tables in catalog.yaml."""
    cat = catalog or load_catalog()
    docs: list[RetrievalDocument] = []

    for tbl in cat.tables:
        if not tbl.allow_query:
            continue

        col_descriptions = " ".join(
            f"{col.name} ({col.type}): {col.description.strip()}" for col in tbl.columns
        )
        fk_descriptions = " ".join(
            f"joins {fk.target_table} on {fk.join_condition} ({fk.description.strip()})"
            for fk in tbl.foreign_keys
        )
        triggers = TABLE_SEMANTIC_TRIGGERS.get(tbl.name, "")
        content = (
            f"Table {tbl.name}. {tbl.description.strip()} Grain: {tbl.grain}. "
            f"Columns: {col_descriptions}. Relationships: {fk_descriptions}. "
            f"Keywords: {triggers}"
        )

        docs.append(
            RetrievalDocument(
                doc_id=f"schema:{tbl.name}",
                corpus="schema",
                title=tbl.name,
                content=content,
                table_name=tbl.name,
                column_names=[c.name for c in tbl.columns],
                tags=["schema", tbl.name],
            )
        )

    return docs


def build_glossary_corpus(glossary: BusinessGlossary | None = None) -> list[RetrievalDocument]:
    """Build indexable business glossary documents from glossary.yaml."""
    gloss = glossary or load_glossary()
    docs: list[RetrievalDocument] = []

    for entry in gloss.terms:
        synonyms_str = ", ".join(entry.synonyms)
        tables_str = ", ".join(entry.referenced_tables)
        filter_str = f" Required filter: {entry.required_filter}." if entry.required_filter else ""
        content = (
            f"Term: {entry.term} ({entry.term.replace('_', ' ')}). "
            f"Synonyms: {synonyms_str}. Definition: {entry.definition.strip()} "
            f"SQL: {entry.sql_expression}.{filter_str} Tables: {tables_str}."
        )
        docs.append(
            RetrievalDocument(
                doc_id=f"glossary:{entry.term}",
                corpus="glossary",
                title=entry.term,
                content=content,
                glossary_term=entry.term,
                tags=["glossary", entry.term, *entry.referenced_tables],
            )
        )

    return docs


def build_few_shot_corpus(
    few_shot_path: Path | None = None,
    items: list[BenchmarkItem] | None = None,
) -> list[RetrievalDocument]:
    """Build indexable few-shot SQL documents strictly from the 'few_shot' benchmark split.

    Raises ValueError if any item belongs to 'dev' or 'test' to prevent benchmark leakage (§11.1).
    """
    if items is not None:
        source_items = items
    else:
        target_path = few_shot_path or DEFAULT_FEW_SHOT_PATH
        if target_path.is_file():
            dataset = load_benchmark_dataset(target_path)
            source_items = dataset.items
        else:
            dataset = build_benchmark_v0()
            source_items = dataset.by_split("few_shot")

    docs: list[RetrievalDocument] = []
    for item in source_items:
        if item.split != "few_shot":
            raise ValueError(
                f"Benchmark leakage violation: item '{item.id}' from split '{item.split}' "
                "cannot be indexed into the few-shot retrieval corpus."
            )
        if item.expected_status != "ok" or not item.gold_sql:
            continue

        tables_str = " ".join(item.expected_tables)
        tags_str = " ".join(item.tags)
        content = f"Question: {item.question} Tables: {tables_str} Tags: {tags_str}"

        docs.append(
            RetrievalDocument(
                doc_id=f"few_shot:{item.id}",
                corpus="few_shot",
                title=item.id,
                content=content,
                few_shot_question=item.question,
                few_shot_sql=item.gold_sql,
                template_id=item.template_id,
                tags=item.tags,
            )
        )

    return docs
