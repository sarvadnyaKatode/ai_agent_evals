"""Health check endpoint verifying Ollama, Qdrant, Phoenix, MCP, and datasets."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.observability.phoenix import check_phoenix_health, is_phoenix_active

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Comprehensive dependency health check for BankAssist AI."""
    settings = request.app.state.settings
    ollama = request.app.state.ollama
    retriever = request.app.state.retriever
    mcp_client = request.app.state.mcp_client
    repo = request.app.state.repo

    ollama_status = await ollama.validate_startup()
    qdrant_status = await retriever.health_check()
    phoenix_reachable = check_phoenix_health(settings.phoenix_collector_endpoint)
    mcp_status = await mcp_client.health_check()

    try:
        repo.ensure_loaded()
        data_ok = len(repo.customers) > 0
        data_counts = {
            "customers": len(repo.customers),
            "accounts": len(repo.accounts),
            "transactions": len(repo.transactions),
            "cards": len(repo.cards),
            "loans": len(repo.loans),
            "branches": len(repo.branches),
        }
    except Exception as exc:
        data_ok = False
        data_counts = {"error": str(exc)}

    overall = (
        ollama_status.reachable
        and ollama_status.chat_model_ready
        and ollama_status.embed_model_ready
        and qdrant_status.get("reachable", False)
        and qdrant_status.get("points_count", 0) > 0
        and mcp_status.healthy
        and data_ok
    )

    return {
        "status": "healthy" if overall else "degraded",
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "prompt_version": settings.prompt_version,
        "is_synthetic_demo": True,
        "services": {
            "ollama": {
                "reachable": ollama_status.reachable,
                "base_url": settings.ollama_base_url,
                "chat_model": settings.ollama_chat_model,
                "chat_model_ready": ollama_status.chat_model_ready,
                "embed_model": settings.ollama_embed_model,
                "embed_model_ready": ollama_status.embed_model_ready,
                "embedding_dimension": ollama_status.embedding_dimension,
                "available_models": ollama_status.available_models,
                "errors": ollama_status.errors,
            },
            "qdrant": qdrant_status,
            "phoenix": {
                "enabled": settings.phoenix_enabled,
                "reachable": phoenix_reachable,
                "tracing_registered": is_phoenix_active(),
                "project_name": settings.phoenix_project_name,
                "ui_url": settings.phoenix_ui_url,
            },
            "mcp": {
                "healthy": mcp_status.healthy,
                "transport": mcp_status.transport,
                "available_tools": mcp_status.available_tools,
                "error": mcp_status.error,
            },
            "synthetic_data": {
                "loaded": data_ok,
                "counts": data_counts,
            },
        },
    }
