"""Live integration tests requiring running Ollama, Qdrant, and Arize Phoenix."""

from __future__ import annotations

import pytest

from app.agent.orchestrator import BankingAgentOrchestrator
from app.banking.repository import BankingRepository
from app.config import get_settings
from app.mcp.client import BankingMCPClient
from app.observability.phoenix import check_phoenix_health, init_phoenix_tracing
from app.rag.embeddings import OllamaClient
from app.rag.retriever import RAGRetriever


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_end_to_end_rag_mcp_combined_and_phoenix() -> None:
    settings = get_settings()
    init_phoenix_tracing(
        enabled=settings.phoenix_enabled,
        project_name=settings.phoenix_project_name,
        collector_endpoint=settings.phoenix_collector_endpoint,
        otlp_endpoint=settings.resolved_otlp_endpoint,
    )
    assert check_phoenix_health(settings.phoenix_collector_endpoint), "Phoenix not reachable"

    repo = BankingRepository(data_dir=settings.data_path)
    repo.load()
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
    )
    retriever = RAGRetriever(
        ollama_client=ollama,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
        top_k=settings.rag_top_k,
        similarity_threshold=settings.rag_similarity_threshold,
    )
    mcp_client = BankingMCPClient(transport=settings.mcp_transport, data_dir=str(settings.data_path))
    orch = BankingAgentOrchestrator(settings, repo, ollama, retriever, mcp_client)

    # Combined RAG + MCP query
    resp = await orch.handle_query(
        "Why was my UPI transaction TXN-10001 charged an ₹18 fee?",
        customer_id="CUST-1001",
    )
    assert resp.success
    assert resp.intent == "combined_rag_mcp"
    assert resp.trace_id
    assert any(d["document_id"] == "POL-UPI-003" for d in resp.retrieved_documents)
    assert any(t["tool_name"] == "get_transaction_status" and t["status"] == "success" for t in resp.tool_executions)
