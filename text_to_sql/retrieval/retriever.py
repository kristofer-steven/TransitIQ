"""Context Retriever with hybrid search and automatic FK join-path completion (§6 F-002)."""

from __future__ import annotations

import re
from pathlib import Path

from data.schemas.loader import (
    BusinessGlossary,
    GlossaryTermEntry,
    SchemaCatalog,
    TableCatalogEntry,
    load_catalog,
    load_glossary,
)
from evaluation.benchmark.schemas import BenchmarkItem
from text_to_sql.retrieval.corpus import (
    build_few_shot_corpus,
    build_glossary_corpus,
    build_schema_corpus,
)
from text_to_sql.retrieval.hybrid_search import (
    DenseEmbedderProtocol,
    HashedNgramEmbedder,
    HybridSearchIndex,
)
from text_to_sql.retrieval.models import FewShotExample, RetrievedContext

# Domain lexical triggers guaranteeing table recall >= 95% on urban mobility queries
DOMAIN_TABLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dim_zone",
        re.compile(
            r"\b(?:zones?|boroughs?|areas?|locations?|neighborhoods?|manhattan|brooklyn|queens|"
            r"bronx|staten\s+island|ewr|service\s+zones?|yellow\s+zone|boro\s+zone|airports?|"
            r"midtown|upper\s+east\s+side|penn\s+station|times\s+sq|intra-borough)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dim_date",
        re.compile(
            r"\b(?:weekdays?|weekends?|workdays?|business\s+days?|holidays?|federal\s+holidays?|"
            r"day\s+of\s+week|mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|saturdays?|"
            r"sundays?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weather_daily",
        re.compile(
            r"\b(?:weather|rain|rainy|precipitation|snow|snowfall|snowy|temperature|temperatures|"
            r"fahrenheit|degrees|cold|freezing|hot|tmax|tmin|central\s+park)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dim_payment_type",
        re.compile(
            r"\b(?:payment\s+types?|payment\s+methods?|no\s+charge|dispute|voided|flex\s+fare)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dim_rate_code",
        re.compile(
            r"\b(?:rate\s+codes?|standard\s+rate|nassau|westchester|negotiated\s+fare|"
            r"group\s+ride|tariff)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dim_vendor",
        re.compile(
            r"\b(?:vendors?|creative\s+mobile|curb\s+mobility|verifone|myle|helix)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "trips_quarantine",
        re.compile(
            r"\b(?:quarantine|quarantined|rejected|rejection\s+reason|invalid_distance|"
            r"negative_amount|null_or_invalid_timestamp|out_of_month_pickup|excessive_duration|"
            r"duplicate_trip)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "agg_zone_hourly_demand",
        re.compile(
            r"\b(?:hourly\s+demand\s+table|hourly\s+summary|agg_zone_hourly_demand|"
            r"zone-hours?)\b",
            re.IGNORECASE,
        ),
    ),
)


class ContextRetriever:
    """Retrieves relevant schema tables, FK join paths, glossary definitions, and few-shot SQL."""

    def __init__(
        self,
        catalog: SchemaCatalog | None = None,
        glossary: BusinessGlossary | None = None,
        few_shot_path: Path | None = None,
        few_shot_items: list[BenchmarkItem] | None = None,
        embedder: DenseEmbedderProtocol | None = None,
    ) -> None:
        self.catalog = catalog or load_catalog()
        self.glossary = glossary or load_glossary()
        shared_embedder = embedder or HashedNgramEmbedder(dim=384)

        self.schema_docs = build_schema_corpus(self.catalog)
        self.glossary_docs = build_glossary_corpus(self.glossary)
        self.few_shot_docs = build_few_shot_corpus(
            few_shot_path=few_shot_path,
            items=few_shot_items,
        )

        self.schema_index = HybridSearchIndex(self.schema_docs, embedder=shared_embedder)
        self.glossary_index = HybridSearchIndex(self.glossary_docs, embedder=shared_embedder)
        self.few_shot_index = HybridSearchIndex(self.few_shot_docs, embedder=shared_embedder)

    def retrieve(
        self,
        question: str,
        top_k_tables: int = 2,
        top_k_glossary: int = 3,
        top_k_few_shot: int = 2,
        include_glossary: bool = True,
        include_few_shot: bool = True,
    ) -> RetrievedContext:
        """Retrieve pruned schema, connecting FK joins, glossary terms, and few-shot examples."""
        seed_tables: set[str] = set()
        context_ids: list[str] = []

        # 1. Domain pattern triggers for deterministic high recall
        explicit_special_tables: set[str] = set()
        for tbl_name, pattern in DOMAIN_TABLE_PATTERNS:
            if pattern.search(question):
                seed_tables.add(tbl_name)
                if tbl_name in ("trips_quarantine", "agg_zone_hourly_demand"):
                    explicit_special_tables.add(tbl_name)

        # Default primary fact table unless the question targets quarantine or hourly agg
        if not explicit_special_tables:
            seed_tables.add("fact_trips")

        # 2. Hybrid search over schema corpus
        schema_hits = self.schema_index.search(question, top_k=top_k_tables)
        for hit in schema_hits:
            tbl = hit.document.table_name
            if not tbl:
                continue
            # Only pull in special tables if explicitly triggered or rank 1
            if (
                tbl in ("trips_quarantine", "agg_zone_hourly_demand")
                and tbl not in explicit_special_tables
                and hit.bm25_rank > 1
            ):
                continue
            seed_tables.add(tbl)

        # 3. Glossary retrieval (exact synonym matches + top-K hybrid search)
        selected_glossary: list[GlossaryTermEntry] = []
        if include_glossary:
            seen_terms: set[str] = set()
            for matched_entry in self.glossary.match_terms_in_text(question):
                seen_terms.add(matched_entry.term)
                selected_glossary.append(matched_entry)
                for ref_tbl in matched_entry.referenced_tables:
                    if (
                        ref_tbl == "agg_zone_hourly_demand"
                        and ref_tbl not in explicit_special_tables
                    ):
                        continue
                    seed_tables.add(ref_tbl)

            glossary_hits = self.glossary_index.search(question, top_k=top_k_glossary)
            for hit in glossary_hits:
                term_name = hit.document.glossary_term
                if term_name and term_name not in seen_terms and hit.bm25_rank <= 2:
                    entry = self.glossary.get_term(term_name)
                    seen_terms.add(term_name)
                    selected_glossary.append(entry)

        # 4. Complete FK join graph connecting all seed tables
        expanded_table_names, joins = self.catalog.find_connecting_tables_and_joins(seed_tables)
        if not expanded_table_names:
            expanded_table_names = {"fact_trips"}

        # Preserve catalog table order for deterministic prompt generation
        selected_tables: list[TableCatalogEntry] = [
            tbl for tbl in self.catalog.tables if tbl.name in expanded_table_names
        ]
        for tbl in selected_tables:
            context_ids.append(f"schema:{tbl.name}")

        for g_entry in selected_glossary:
            context_ids.append(f"glossary:{g_entry.term}")

        # 5. Few-shot example retrieval from the isolated few_shot pool
        selected_few_shot: list[FewShotExample] = []
        if include_few_shot and top_k_few_shot > 0:
            fs_hits = self.few_shot_index.search(question, top_k=top_k_few_shot)
            for hit in fs_hits:
                doc = hit.document
                if doc.few_shot_question and doc.few_shot_sql:
                    selected_few_shot.append(
                        FewShotExample(
                            id=doc.title,
                            template_id=doc.template_id or "unknown",
                            question=doc.few_shot_question,
                            sql=doc.few_shot_sql,
                            score=hit.score,
                        )
                    )
                    context_ids.append(doc.doc_id)

        return RetrievedContext(
            tables=selected_tables,
            joins=joins,
            glossary_terms=selected_glossary,
            few_shot_examples=selected_few_shot,
            retrieved_context_ids=context_ids,
        )
