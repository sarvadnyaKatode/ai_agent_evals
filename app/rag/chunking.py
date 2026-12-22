"""Configurable token-approximate document chunking preserving metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.banking.models import KnowledgeDocument


@dataclass
class DocumentChunk:
    chunk_id: str
    document_id: str
    title: str
    category: str
    source_type: str
    version: str
    effective_date: str
    chunk_index: int
    total_chunks: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _approx_tokenize(text: str) -> list[str]:
    """Whitespace word tokenizer used as a deterministic zero-dependency token proxy."""
    return text.split()


def chunk_document(
    doc: KnowledgeDocument,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    """Split a KnowledgeDocument into overlapping chunks preserving all metadata.

    Note: Uses whitespace-word tokens (1 word ≈ 1.3 LLM subword tokens). For typical
    policy documents under `chunk_size`, returns a single enriched chunk containing
    the document title and ID header to improve semantic recall.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    header = f"[{doc.document_id}] {doc.title} ({doc.category} / {doc.source_type})\n"
    full_text = f"{header}{doc.content.strip()}"
    words = _approx_tokenize(full_text)

    if len(words) <= chunk_size:
        raw_chunks = [full_text]
    else:
        raw_chunks = []
        step = chunk_size - chunk_overlap
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            chunk_text = " ".join(window)
            if start > 0:
                chunk_text = f"{header}{chunk_text}"
            raw_chunks.append(chunk_text)
            if start + chunk_size >= len(words):
                break

    total = len(raw_chunks)
    result: list[DocumentChunk] = []
    for idx, content in enumerate(raw_chunks):
        chunk_id = f"{doc.document_id}::chunk-{idx}"
        result.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=doc.document_id,
                title=doc.title,
                category=doc.category,
                source_type=doc.source_type,
                version=doc.version,
                effective_date=doc.effective_date,
                chunk_index=idx,
                total_chunks=total,
                content=content,
                metadata={
                    "chunk_id": chunk_id,
                    "document_id": doc.document_id,
                    "title": doc.title,
                    "category": doc.category,
                    "source_type": doc.source_type,
                    "version": doc.version,
                    "effective_date": doc.effective_date,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "is_synthetic_demo": doc.is_synthetic_demo,
                },
            )
        )
    return result


def chunk_documents(
    docs: list[KnowledgeDocument],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return chunks
