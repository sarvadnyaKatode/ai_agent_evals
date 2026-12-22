"""CLI script to ingest synthetic banking knowledge documents into Qdrant."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.banking.repository import BankingRepository
from app.config import get_settings
from app.rag.embeddings import OllamaClient
from app.rag.ingestion import DocumentIngestor


async def run_ingestion(
    *,
    recreate: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    collection: str | None = None,
) -> dict:
    settings = get_settings()
    repo = BankingRepository(data_dir=settings.data_path)
    documents = repo.load_knowledge_documents()

    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    validation = await ollama.validate_startup()
    if not validation.reachable or not validation.embed_model_ready:
        raise RuntimeError(
            "Ollama embedding model validation failed:\n- " + "\n- ".join(validation.errors)
        )

    ingestor = DocumentIngestor(
        ollama_client=ollama,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection_name=collection or settings.qdrant_collection_name,
        distance=settings.qdrant_distance,
        chunk_size=chunk_size if chunk_size is not None else settings.rag_chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.rag_chunk_overlap,
    )
    return await ingestor.ingest(documents, recreate_collection=recreate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest BankAssist knowledge docs into Qdrant")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection first")
    parser.add_argument("--chunk-size", type=int, default=None, help="Override chunk size (tokens)")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Override chunk overlap")
    parser.add_argument("--collection", type=str, default=None, help="Override Qdrant collection")
    args = parser.parse_args()

    result = asyncio.run(
        run_ingestion(
            recreate=args.recreate,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            collection=args.collection,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
