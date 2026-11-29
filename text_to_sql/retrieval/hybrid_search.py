"""In-process Hybrid Search combining BM25 and Dense Cosine Similarity via RRF (§10 PRD)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

from text_to_sql.retrieval.models import RetrievalDocument, ScoredDocument

TOKEN_RE = re.compile(r"[a-z0-9_]+")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "of",
        "for",
        "to",
        "from",
        "by",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "what",
        "which",
        "how",
        "many",
        "much",
        "show",
        "list",
        "give",
        "me",
        "that",
        "this",
        "all",
        "and",
        "or",
        "as",
    }
)

SYNONYM_STEM_MAP: dict[str, str] = {
    "trips": "trip",
    "rides": "ride",
    "taxis": "taxi",
    "cabs": "taxi",
    "cab": "taxi",
    "zones": "zone",
    "boroughs": "borough",
    "areas": "zone",
    "area": "zone",
    "locations": "zone",
    "location": "zone",
    "pickups": "pickup",
    "picked": "pickup",
    "started": "pickup",
    "starting": "pickup",
    "originating": "pickup",
    "dropoffs": "dropoff",
    "dropping": "dropoff",
    "ended": "dropoff",
    "ending": "dropoff",
    "holidays": "holiday",
    "weekdays": "weekday",
    "weekends": "weekend",
    "passengers": "passenger",
    "vendors": "vendor",
    "methods": "method",
    "types": "type",
    "codes": "code",
    "fares": "fare",
    "tips": "tip",
    "tolls": "toll",
    "hours": "hour",
    "days": "day",
    "miles": "mile",
    "minutes": "minute",
    "inches": "inch",
    "degrees": "degree",
    "rainy": "rain",
    "rained": "rain",
    "snowy": "snow",
    "snowed": "snow",
    "quarantined": "quarantine",
    "rejected": "quarantine",
}


def tokenize_text(text: str) -> list[str]:
    """Tokenize and normalize text with domain-aware stemming and stopword filtering."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    normalized: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        stemmed = SYNONYM_STEM_MAP.get(tok, tok)
        if len(stemmed) > 3 and stemmed.endswith("s") and not stemmed.endswith("ss"):
            singular = SYNONYM_STEM_MAP.get(stemmed, stemmed[:-1])
            stemmed = singular
        normalized.append(stemmed)
    return normalized


class DenseEmbedderProtocol(Protocol):
    """Protocol for swappable dense vector embedding models."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into an L2-normalized (N, D) float32 matrix."""


class HashedNgramEmbedder:
    """Fast, deterministic L2-normalized word + character n-gram dense embedder in NumPy.

    Requires zero network downloads while capturing both lexical and subword similarity.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _extract_features(self, text: str) -> list[str]:
        tokens = tokenize_text(text)
        features: list[str] = [f"w:{t}" for t in tokens]
        # Word bigrams
        for i in range(len(tokens) - 1):
            features.append(f"b:{tokens[i]}_{tokens[i + 1]}")
        # Character 4-grams across normalized tokens
        joined = " ".join(tokens)
        padded = f"^{joined}$"
        for i in range(max(len(padded) - 3, 0)):
            features.append(f"c:{padded[i : i + 4]}")
        return features

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode `texts` into an L2-normalized float32 matrix of shape (len(texts), self.dim)."""
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            feats = self._extract_features(text)
            for feat in feats:
                digest = hashlib.md5(feat.encode("utf-8"), usedforsecurity=False).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                weight = 2.0 if feat.startswith(("w:", "b:")) else 0.5
                matrix[row_idx, bucket] += sign * weight

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return matrix / norms


class SentenceTransformerEmbedder:
    """Optional wrapper around sentence-transformers (e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)


class _OkapiBM25Scorer:
    """Self-contained Okapi BM25 scorer supporting identical semantics to rank_bm25.BM25Okapi."""

    def __init__(
        self,
        tokenized_corpus: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(tokenized_corpus)
        self.doc_freqs: list[dict[str, int]] = []
        self.idf: dict[str, float] = {}
        self.doc_len: list[int] = []

        df_counts: dict[str, int] = {}
        total_len = 0
        for doc_tokens in tokenized_corpus:
            length = len(doc_tokens)
            self.doc_len.append(length)
            total_len += length
            freqs: dict[str, int] = {}
            for tok in doc_tokens:
                freqs[tok] = freqs.get(tok, 0) + 1
            self.doc_freqs.append(freqs)
            for tok in freqs:
                df_counts[tok] = df_counts.get(tok, 0) + 1

        self.avgdl = (total_len / self.corpus_size) if self.corpus_size > 0 else 1.0
        for tok, df in df_counts.items():
            self.idf[tok] = math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        """Compute BM25 score for every document in the corpus against `query_tokens`."""
        scores = np.zeros(self.corpus_size, dtype=np.float64)
        if not self.corpus_size or not query_tokens:
            return scores

        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_len[idx]
            norm_denom = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-8)))
            doc_score = 0.0
            for q_tok in query_tokens:
                tf = freqs.get(q_tok, 0)
                if tf > 0:
                    idf_val = self.idf.get(q_tok, 0.0)
                    doc_score += idf_val * (tf * (self.k1 + 1.0)) / (tf + norm_denom)
            scores[idx] = doc_score
        return scores


class HybridSearchIndex:
    """In-process hybrid index merging BM25 lexical search and dense cosine similarity via RRF."""

    def __init__(
        self,
        documents: list[RetrievalDocument],
        embedder: DenseEmbedderProtocol | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.documents = list(documents)
        self.embedder: DenseEmbedderProtocol = embedder or HashedNgramEmbedder(dim=384)
        self.rrf_k = rrf_k

        self.tokenized_docs = [tokenize_text(doc.content) for doc in self.documents]
        self.bm25 = _OkapiBM25Scorer(self.tokenized_docs)
        self.doc_embeddings: np.ndarray = (
            self.embedder.encode([doc.content for doc in self.documents])
            if self.documents
            else np.zeros((0, 384), dtype=np.float32)
        )

    def search(self, query: str, top_k: int = 5) -> list[ScoredDocument]:
        """Rank documents using Reciprocal Rank Fusion over BM25 and dense cosine similarity."""
        if not self.documents or top_k <= 0:
            return []

        q_tokens = tokenize_text(query)
        bm25_scores = self.bm25.get_scores(q_tokens)

        q_vec = self.embedder.encode([query])[0]
        dense_scores = np.dot(self.doc_embeddings, q_vec)

        # argsort descending (ties broken deterministically by document index)
        n_docs = len(self.documents)
        bm25_order = sorted(range(n_docs), key=lambda i: (-float(bm25_scores[i]), i))
        dense_order = sorted(range(n_docs), key=lambda i: (-float(dense_scores[i]), i))

        bm25_ranks = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, start=1)}
        dense_ranks = {doc_idx: rank for rank, doc_idx in enumerate(dense_order, start=1)}

        scored: list[ScoredDocument] = []
        for idx, doc in enumerate(self.documents):
            b_rank = bm25_ranks[idx]
            d_rank = dense_ranks[idx]
            # Boost BM25 slightly when exact lexical overlap exists
            bm25_weight = 1.2 if bm25_scores[idx] > 0 else 0.4
            rrf_score = (bm25_weight / (self.rrf_k + b_rank)) + (1.0 / (self.rrf_k + d_rank))
            scored.append(
                ScoredDocument(
                    document=doc,
                    score=round(float(rrf_score), 6),
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                )
            )

        scored.sort(key=lambda item: (-item.score, item.bm25_rank, item.dense_rank))
        return scored[:top_k]
