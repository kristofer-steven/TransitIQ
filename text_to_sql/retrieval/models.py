"""Data models for hybrid context retrieval (schema, glossary, and few-shot SQL examples)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from data.schemas.loader import (
    ForeignKeyEntry,
    GlossaryTermEntry,
    TableCatalogEntry,
)

CorpusType = Literal["schema", "glossary", "few_shot"]


class RetrievalDocument(BaseModel):
    """A single indexable document belonging to the schema, glossary, or few-shot corpus."""

    doc_id: str = Field(description="Globally unique document ID (e.g., 'schema:dim_zone').")
    corpus: CorpusType = Field(description="Corpus type ('schema', 'glossary', or 'few_shot').")
    title: str = Field(description="Human-readable title or canonical identifier.")
    content: str = Field(description="Full searchable text indexed by BM25 and dense embeddings.")
    table_name: str | None = None
    column_names: list[str] = Field(default_factory=list)
    glossary_term: str | None = None
    few_shot_question: str | None = None
    few_shot_sql: str | None = None
    template_id: str | None = None
    tags: list[str] = Field(default_factory=list)


class ScoredDocument(BaseModel):
    """A retrieval document ranked by Reciprocal Rank Fusion (BM25 + Dense Cosine)."""

    document: RetrievalDocument
    score: float
    bm25_rank: int
    dense_rank: int


class FewShotExample(BaseModel):
    """A retrieved question-to-SQL example from the isolated few-shot pool."""

    id: str
    template_id: str
    question: str
    sql: str
    score: float


class RetrievedContext(BaseModel):
    """Assembled RAG context passed to the prompt builder for a single user question."""

    tables: list[TableCatalogEntry] = Field(default_factory=list)
    joins: list[ForeignKeyEntry] = Field(default_factory=list)
    glossary_terms: list[GlossaryTermEntry] = Field(default_factory=list)
    few_shot_examples: list[FewShotExample] = Field(default_factory=list)
    retrieved_context_ids: list[str] = Field(default_factory=list)

    def table_names(self) -> list[str]:
        """Return ordered list of retrieved table names."""
        return [t.name for t in self.tables]

    def glossary_term_names(self) -> list[str]:
        """Return ordered list of retrieved business glossary term names."""
        return [g.term for g in self.glossary_terms]
