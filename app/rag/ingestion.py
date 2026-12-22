"""Document ingestion pipeline loading synthetic policies into Qdrant."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.banking.models import KnowledgeDocument
from app.rag.chunking import DocumentChunk, chunk_documents
from app.rag.embeddings import OllamaClient

logger = logging.getLogger(__name__)


def _deterministic_point_id(chunk_id: str) -> str:
    """Convert a string chunk_id into a stable UUIDv5 for Qdrant point storage."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"bankassist:{chunk_id}"))


class DocumentIngestor:
    """Chunks knowledge docs, embeds with Ollama, and upserts into Qdrant."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        qdrant_url: str,
        collection_name: str,
        qdrant_api_key: str = "",
        distance: str = "Cosine",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.ollama = ollama_client
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.qdrant_api_key = qdrant_api_key or None
        self.distance = distance
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _make_client(self) -> AsyncQdrantClient:
        return AsyncQdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)

    def _distance_enum(self) -> models.Distance:
        mapping = {
            "cosine": models.Distance.COSINE,
            "dot": models.Distance.DOT,
            "euclid": models.Distance.EUCLID,
        }
        return mapping.get(self.distance.lower(), models.Distance.COSINE)

    async def ingest(
        self,
        documents: list[KnowledgeDocument],
        *,
        recreate_collection: bool = False,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Chunk, embed, and upsert all documents into Qdrant."""
        chunks: list[DocumentChunk] = chunk_documents(
            documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not chunks:
            return {"documents": 0, "chunks": 0, "collection": self.collection_name}

        # Embed first batch to discover vector dimension dynamically
        first_texts = [c.content for c in chunks[:batch_size]]
        first_vecs = await self.ollama.embed_batch(first_texts)
        dim = len(first_vecs[0])

        client = self._make_client()
        try:
            exists = await client.collection_exists(self.collection_name)
            if exists and recreate_collection:
                await client.delete_collection(self.collection_name)
                exists = False

            if not exists:
                await client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=dim,
                        distance=self._distance_enum(),
                    ),
                )
                # Payload indexes for fast metadata filtering
                for field_name in ("category", "source_type", "document_id"):
                    await client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )

            total_upserted = 0
            all_vecs: list[list[float]] = list(first_vecs)
            for start in range(batch_size, len(chunks), batch_size):
                batch_texts = [c.content for c in chunks[start : start + batch_size]]
                all_vecs.extend(await self.ollama.embed_batch(batch_texts))

            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_vecs = all_vecs[start : start + batch_size]
                points = [
                    models.PointStruct(
                        id=_deterministic_point_id(chunk.chunk_id),
                        vector=vec,
                        payload={**chunk.metadata, "content": chunk.content},
                    )
                    for chunk, vec in zip(batch_chunks, batch_vecs, strict=True)
                ]
                await client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )
                total_upserted += len(points)

            return {
                "documents": len(documents),
                "chunks": total_upserted,
                "embedding_dimension": dim,
                "collection": self.collection_name,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "embed_model": self.ollama.embed_model,
            }
        finally:
            await client.close()
