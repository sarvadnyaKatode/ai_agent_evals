"""FastAPI entrypoint for BankAssist AI (DEMO / SYNTHETIC DATA ONLY)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.orchestrator import BankingAgentOrchestrator
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.banking.repository import BankingRepository
from app.config import get_settings
from app.mcp.client import BankingMCPClient
from app.observability.phoenix import init_phoenix_tracing
from app.rag.embeddings import OllamaClient
from app.rag.retriever import RAGRetriever
from app.safety.input_guardrails import SlidingWindowRateLimiter
from app.storage.telemetry_store import TelemetryStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("bankassist")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    # 1. Initialize Arize Phoenix OpenTelemetry tracing
    init_phoenix_tracing(
        enabled=settings.phoenix_enabled,
        project_name=settings.phoenix_project_name,
        collector_endpoint=settings.phoenix_collector_endpoint,
        otlp_endpoint=settings.resolved_otlp_endpoint,
    )

    # 2. Load synthetic banking repository
    repo = BankingRepository(data_dir=settings.data_path)
    try:
        repo.load()
        logger.info("Loaded synthetic datasets: %d customers, %d accounts", len(repo.customers), len(repo.accounts))
    except FileNotFoundError as exc:
        logger.warning("Synthetic datasets not yet generated: %s", exc)

    # 3. Initialize Ollama client & validate startup models
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    if settings.app_env != "test":
        validation = await ollama.validate_startup()
        if validation.errors:
            msg = "Ollama startup validation warnings:\n- " + "\n- ".join(validation.errors)
            if settings.ollama_startup_strict:
                raise RuntimeError(msg)
            logger.warning(msg)
        else:
            logger.info(
                "Ollama validated: chat=%s, embed=%s (dim=%s)",
                settings.ollama_chat_model,
                settings.ollama_embed_model,
                validation.embedding_dimension,
            )

    # 4. Initialize Qdrant retriever, MCP client, telemetry store, and orchestrator
    retriever = RAGRetriever(
        ollama_client=ollama,
        qdrant_url=settings.qdrant_url,
        qdrant_api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection_name,
        top_k=settings.rag_top_k,
        similarity_threshold=settings.rag_similarity_threshold,
        min_rerank_score=settings.rag_min_rerank_score,
        relative_score_ratio=settings.rag_relative_score_ratio,
        enable_reranking=settings.rag_enable_reranking,
    )
    mcp_client = BankingMCPClient(
        transport=settings.mcp_transport,
        server_url=settings.mcp_server_url,
        data_dir=str(settings.data_path),
        timeout_seconds=settings.mcp_tool_timeout_seconds,
        max_retries=settings.mcp_max_retries,
    )
    telemetry = TelemetryStore(settings.runtime_db_path)
    orchestrator = BankingAgentOrchestrator(
        settings=settings,
        repo=repo,
        ollama=ollama,
        retriever=retriever,
        mcp_client=mcp_client,
        telemetry=telemetry,
    )

    app.state.settings = settings
    app.state.repo = repo
    app.state.ollama = ollama
    app.state.retriever = retriever
    app.state.mcp_client = mcp_client
    app.state.telemetry = telemetry
    app.state.orchestrator = orchestrator
    app.state.rate_limiter = SlidingWindowRateLimiter(settings.rate_limit_requests_per_minute)

    yield
    logger.info("BankAssist AI shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Demonstration Banking Customer Support AI Agent with RAG (Qdrant + Ollama), "
            "Model Context Protocol (MCP), Arize Phoenix observability, and automated evaluations. "
            "SYNTHETIC DEMO DATA ONLY."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(chat_router)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "app": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/api/health",
            "notice": "SYNTHETIC DEMO DATA ONLY - NOT A REAL BANK",
        }

    return app


app = create_app()
