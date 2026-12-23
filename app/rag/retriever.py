"""Semantic retriever backed by Qdrant with metadata filtering and reranking."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.rag.embeddings import OllamaClient

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "when", "where", "which", "who", "how", "why", "does", "did", "can",
    "is", "in", "on", "of", "to", "a", "an", "my", "me", "i", "it", "be", "at",
    "by", "or", "if", "not", "all", "any", "do", "has", "have", "had",
}


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    title: str
    category: str
    source_type: str
    content: str
    score: float
    vector_score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "category": self.category,
            "source_type": self.source_type,
            "content": self.content,
            "score": round(self.score, 4),
            "vector_score": round(self.vector_score, 4),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "metadata": self.metadata,
        }


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    embed_latency_ms: float
    search_latency_ms: float
    rerank_latency_ms: float = 0.0
    filters_applied: dict[str, str] = field(default_factory=dict)

    @property
    def document_ids(self) -> list[str]:
        seen: list[str] = []
        for c in self.chunks:
            if c.document_id not in seen:
                seen.append(c.document_id)
        return seen


def _lexical_overlap_score(query: str, text: str) -> float:
    """Compute stopword-filtered normalized token overlap between query and text."""
    q_tokens = {
        t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 1 and t not in _STOPWORDS
    }
    if not q_tokens:
        return 0.0
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    overlap = len(q_tokens & t_tokens)
    return overlap / len(q_tokens)


class RAGRetriever:
    """Queries Qdrant using Ollama embeddings with title-weighted reranking and noise pruning."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        qdrant_url: str,
        collection_name: str,
        qdrant_api_key: str = "",
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        min_rerank_score: float = 0.50,
        relative_score_ratio: float = 0.78,
        enable_reranking: bool = True,
    ) -> None:
        self.ollama = ollama_client
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.qdrant_api_key = qdrant_api_key or None
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.min_rerank_score = min_rerank_score
        self.relative_score_ratio = relative_score_ratio
        self.enable_reranking = enable_reranking

    def _make_client(self) -> AsyncQdrantClient:
        return AsyncQdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)

    async def health_check(self) -> dict[str, Any]:
        client = self._make_client()
        try:
            exists = await client.collection_exists(self.collection_name)
            count = 0
            if exists:
                info = await client.get_collection(self.collection_name)
                count = int(info.points_count or 0)
            return {
                "reachable": True,
                "collection": self.collection_name,
                "collection_exists": exists,
                "points_count": count,
            }
        except Exception as exc:
            return {
                "reachable": False,
                "collection": self.collection_name,
                "collection_exists": False,
                "points_count": 0,
                "error": str(exc),
            }
        finally:
            await client.close()

    def _build_filter(self, filters: dict[str, str] | None) -> models.Filter | None:
        if not filters:
            return None
        must: list[models.Condition] = []
        for key, value in filters.items():
            if value and key in ("category", "source_type", "document_id"):
                must.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
        return models.Filter(must=must) if must else None

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filters: dict[str, str] | None = None,
        enable_reranking: bool | None = None,
    ) -> RetrievalResult:
        """Embed query, search Qdrant, filter by threshold, and optionally rerank."""
        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold if similarity_threshold is not None else self.similarity_threshold
        )
        do_rerank = self.enable_reranking if enable_reranking is None else enable_reranking
        fetch_k = min(k * 2, 20) if do_rerank else k

        t0 = time.perf_counter()
        query_vec = await self.ollama.embed_text(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        qdrant_filter = self._build_filter(filters)
        client = self._make_client()
        try:
            response = await client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                query_filter=qdrant_filter,
                limit=fetch_k,
                with_payload=True,
                score_threshold=threshold if threshold > 0 else None,
            )
            points = response.points
        finally:
            await client.close()
        search_ms = (time.perf_counter() - t1) * 1000.0

        chunks: list[RetrievedChunk] = []
        for pt in points:
            payload = pt.payload or {}
            v_score = float(pt.score)
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    document_id=str(payload.get("document_id", "UNKNOWN")),
                    title=str(payload.get("title", "")),
                    category=str(payload.get("category", "")),
                    source_type=str(payload.get("source_type", "")),
                    content=str(payload.get("content", "")),
                    score=v_score,
                    vector_score=v_score,
                    metadata={
                        key: val
                        for key, val in payload.items()
                        if key != "content"
                    },
                )
            )

        rerank_ms = 0.0
        if do_rerank and chunks:
            t2 = time.perf_counter()
            for c in chunks:
                title_lex = _lexical_overlap_score(query, f"{c.title} {c.category.replace('_', ' ')}")
                body_lex = _lexical_overlap_score(query, f"{c.document_id} {c.content}")
                # Exact document ID mention gets an explicit boost
                id_boost = 0.15 if c.document_id.lower() in query.lower() else 0.0
                combined = 0.58 * c.vector_score + 0.22 * title_lex + 0.20 * body_lex + id_boost
                c.rerank_score = min(1.0, combined)
                c.score = c.rerank_score
            chunks.sort(key=lambda x: x.score, reverse=True)

            # Drop low-confidence hits entirely (helps insufficient-context queries)
            chunks = [c for c in chunks if c.score >= self.min_rerank_score]

            # Relative gap pruning reduces noisy tail chunks while keeping strong multi-doc hits
            if chunks and self.relative_score_ratio > 0:
                cutoff = chunks[0].score * self.relative_score_ratio
                chunks = [c for c in chunks if c.score >= cutoff]

            rerank_ms = (time.perf_counter() - t2) * 1000.0

        return RetrievalResult(
            query=query,
            chunks=chunks[:k],
            embed_latency_ms=round(embed_ms, 2),
            search_latency_ms=round(search_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            filters_applied=filters or {},
        )
