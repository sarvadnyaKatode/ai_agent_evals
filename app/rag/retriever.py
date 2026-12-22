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
    """Compute normalized token overlap between query and candidate chunk."""
    q_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) > 2}
    if not q_tokens:
        return 0.0
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    overlap = len(q_tokens & t_tokens)
    return overlap / len(q_tokens)


class RAGRetriever:
    """Queries Qdrant using Ollama embeddings with optional lexical reranking."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        qdrant_url: str,
        collection_name: str,
        qdrant_api_key: str = "",
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        enable_reranking: bool = True,
    ) -> None:
        self.ollama = ollama_client
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.qdrant_api_key = qdrant_api_key or None
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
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
                lex = _lexical_overlap_score(query, f"{c.document_id} {c.title} {c.content}")
                # Exact document ID mention gets a gentle boost
                id_boost = 0.15 if c.document_id.lower() in query.lower() else 0.0
                combined = 0.72 * c.vector_score + 0.28 * lex + id_boost
                c.rerank_score = min(1.0, combined)
                c.score = c.rerank_score
            chunks.sort(key=lambda x: x.score, reverse=True)
            rerank_ms = (time.perf_counter() - t2) * 1000.0

        return RetrievalResult(
            query=query,
            chunks=chunks[:k],
            embed_latency_ms=round(embed_ms, 2),
            search_latency_ms=round(search_ms, 2),
            rerank_latency_ms=round(rerank_ms, 2),
            filters_applied=filters or {},
        )
