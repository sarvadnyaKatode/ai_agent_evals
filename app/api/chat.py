"""FastAPI chat, customer picker, trace, and real dashboard metrics routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.safety.input_guardrails import SlidingWindowRateLimiter

router = APIRouter(prefix="/api", tags=["chat"])


class ChatMessageInput(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    customer_id: str | None = Field(default=None, description="Synthetic session customer ID, e.g. CUST-1001")
    conversation_id: str | None = None
    history: list[ChatMessageInput] = Field(default_factory=list)


class ChatResponse(BaseModel):
    request_id: str
    trace_id: str
    root_span_id: str
    conversation_id: str
    customer_id: str | None
    answer: str
    intent: str
    retrieved_documents: list[dict[str, Any]]
    tool_executions: list[dict[str, Any]]
    citations: list[str]
    safety_blocked: bool
    safety_category: str
    output_violations: list[str]
    latency_ms: float
    llm_latency_ms: float
    retrieval_latency_ms: float
    tool_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_name: str
    prompt_version: str
    success: bool
    error_message: str | None = None
    phoenix_trace_url: str | None = None


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """Handle a customer banking support query end-to-end."""
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_key = payload.customer_id or (request.client.host if request.client else "anon")
    if not limiter.allow(client_key):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait a moment before sending more messages.",
        )

    orchestrator = request.app.state.orchestrator
    history_dicts = [m.model_dump() for m in payload.history]
    result = await orchestrator.handle_query(
        payload.message,
        customer_id=payload.customer_id,
        conversation_id=payload.conversation_id,
        conversation_history=history_dicts,
    )
    return ChatResponse(**result.to_dict())


@router.get("/customers")
async def list_demo_customers(request: Request) -> dict[str, Any]:
    """List synthetic fictional DemoBank customers for the UI session selector."""
    repo = request.app.state.repo
    return {
        "is_synthetic_demo": True,
        "customers": repo.list_demo_customers(),
    }


@router.get("/metrics")
async def get_metrics(request: Request) -> dict[str, Any]:
    """Return real recorded operational & evaluation metrics from telemetry storage."""
    telemetry = request.app.state.telemetry
    metrics = telemetry.get_dashboard_metrics()
    settings = request.app.state.settings
    metrics["phoenix_ui_url"] = settings.phoenix_ui_url
    metrics["phoenix_project_name"] = settings.phoenix_project_name
    metrics["chat_model"] = settings.ollama_chat_model
    metrics["embed_model"] = settings.ollama_embed_model
    metrics["prompt_version"] = settings.prompt_version
    return metrics


@router.get("/traces")
async def list_recent_traces(request: Request, limit: int = 30) -> dict[str, Any]:
    """Return recent recorded request traces (with Phoenix trace IDs)."""
    telemetry = request.app.state.telemetry
    bounded = max(1, min(limit, 100))
    return {"traces": telemetry.list_recent_requests(limit=bounded)}


@router.get("/eval-runs")
async def list_eval_runs(request: Request, limit: int = 10) -> dict[str, Any]:
    """Return historical evaluation run summaries."""
    telemetry = request.app.state.telemetry
    return {"runs": telemetry.list_eval_runs(limit=max(1, min(limit, 50)))}
