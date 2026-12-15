"""Exact and semantic query result cache with entity-safety guard (§20.2 & §24 PRD)."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from text_to_sql.retrieval.hybrid_search import HashedNgramEmbedder

PUNCT_RE = re.compile(r"[^\w\s]")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

GUARDED_ENTITY_TOKENS: frozenset[str] = frozenset(
    {
        "manhattan",
        "brooklyn",
        "queens",
        "bronx",
        "staten",
        "ewr",
        "yellow",
        "green",
        "jfk",
        "laguardia",
        "newark",
        "midtown",
        "morning",
        "evening",
        "night",
        "nighttime",
        "weekday",
        "weekdays",
        "weekend",
        "weekends",
        "holiday",
        "holidays",
        "rain",
        "rainy",
        "dry",
        "snow",
        "snowy",
        "cash",
        "credit",
        "pickup",
        "dropoff",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)


def normalize_cache_question(question: str) -> str:
    """Normalize a question string for exact-match cache lookup."""
    no_punct = PUNCT_RE.sub(" ", question.lower())
    return " ".join(no_punct.split())


def extract_entity_signature(question: str) -> tuple[frozenset[str], frozenset[str]]:
    """Extract numeric literals and domain entity tokens that must match for a semantic hit."""
    norm = normalize_cache_question(question)
    tokens = set(norm.split())
    entities = frozenset(tokens & GUARDED_ENTITY_TOKENS)
    numbers = frozenset(NUMBER_RE.findall(question))
    return entities, numbers


@dataclass(frozen=True)
class CacheEntry:
    """Cached query payload stored alongside its normalized embedding and entity signature."""

    cache_key: str
    question: str
    as_of_date: str
    schema_version: str
    entity_signature: tuple[frozenset[str], frozenset[str]]
    embedding: np.ndarray
    payload: dict[str, Any]


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of a cache lookup."""

    hit: bool
    tier: str | None = None  # "exact" | "semantic" | None
    similarity: float = 0.0
    payload: dict[str, Any] | None = None


class QueryCache:
    """Thread-safe two-tier (exact + entity-guarded semantic) in-process query cache."""

    def __init__(
        self,
        similarity_threshold: float = 0.94,
        max_entries: int = 500,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._embedder = HashedNgramEmbedder(dim=384)
        self._entries: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()

        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    def _make_key(self, question: str, as_of_date: str, schema_version: str) -> str:
        return f"{schema_version}|{as_of_date}|{normalize_cache_question(question)}"

    def get(
        self,
        question: str,
        as_of_date: str,
        schema_version: str,
    ) -> CacheLookupResult:
        """Look up `question` using exact match first, then entity-guarded semantic match."""
        key = self._make_key(question, as_of_date, schema_version)

        with self._lock:
            exact = self._entries.get(key)
            if exact is not None:
                self.exact_hits += 1
                return CacheLookupResult(
                    hit=True,
                    tier="exact",
                    similarity=1.0,
                    payload=dict(exact.payload),
                )

            if not self._entries:
                self.misses += 1
                return CacheLookupResult(hit=False)

            q_sig = extract_entity_signature(question)
            q_vec = self._embedder.encode([question])[0]

            best_sim = -1.0
            best_entry: CacheEntry | None = None
            for entry in self._entries.values():
                if entry.as_of_date != as_of_date or entry.schema_version != schema_version:
                    continue
                if entry.entity_signature != q_sig:
                    continue
                sim = float(np.dot(entry.embedding, q_vec))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None and best_sim >= self.similarity_threshold:
                self.semantic_hits += 1
                return CacheLookupResult(
                    hit=True,
                    tier="semantic",
                    similarity=round(best_sim, 4),
                    payload=dict(best_entry.payload),
                )

            self.misses += 1
            return CacheLookupResult(hit=False)

    def put(
        self,
        question: str,
        as_of_date: str,
        schema_version: str,
        payload: dict[str, Any],
    ) -> None:
        """Store a successful query result payload in the cache."""
        key = self._make_key(question, as_of_date, schema_version)
        q_sig = extract_entity_signature(question)
        q_vec = self._embedder.encode([question])[0]

        with self._lock:
            if len(self._entries) >= self.max_entries and key not in self._entries:
                # Evict oldest inserted entry (FIFO)
                oldest_key = next(iter(self._entries))
                del self._entries[oldest_key]

            self._entries[key] = CacheEntry(
                cache_key=key,
                question=question,
                as_of_date=as_of_date,
                schema_version=schema_version,
                entity_signature=q_sig,
                embedding=q_vec,
                payload=dict(payload),
            )

    def clear(self) -> None:
        """Clear all cached entries and reset telemetry counters."""
        with self._lock:
            self._entries.clear()
            self.exact_hits = 0
            self.semantic_hits = 0
            self.misses = 0

    @property
    def stats(self) -> dict[str, float | int]:
        """Return cache telemetry (exact_hits, semantic_hits, misses, hit_rate)."""
        total_hits = self.exact_hits + self.semantic_hits
        total = total_hits + self.misses
        return {
            "entries": len(self._entries),
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate": round(total_hits / total, 4) if total > 0 else 0.0,
        }
