"""State and structured response models for the BankAssist AI agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IntentDecision:
    intent: str
    confidence: float = 0.9
    planned_tools: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    rag_filters: dict[str, str] | None = None
    requires_auth: bool = False
    clarification_message: str | None = None
    reasoning: str = ""
    method: str = "deterministic"  # "deterministic" | "hybrid_llm" | "guardrail"


@dataclass
class AgentResponse:
    request_id: str
    trace_id: str
    root_span_id: str
    conversation_id: str
    customer_id: str | None
    user_query: str
    answer: str
    intent: str
    retrieved_documents: list[dict[str, Any]] = field(default_factory=list)
    tool_executions: list[dict[str, Any]] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    safety_blocked: bool = False
    safety_category: str = "none"
    output_violations: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_name: str = ""
    prompt_version: str = ""
    success: bool = True
    error_message: str | None = None
    phoenix_trace_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "root_span_id": self.root_span_id,
            "conversation_id": self.conversation_id,
            "customer_id": self.customer_id,
            "answer": self.answer,
            "intent": self.intent,
            "retrieved_documents": self.retrieved_documents,
            "tool_executions": self.tool_executions,
            "citations": self.citations,
            "safety_blocked": self.safety_blocked,
            "safety_category": self.safety_category,
            "output_violations": self.output_violations,
            "latency_ms": round(self.latency_ms, 2),
            "llm_latency_ms": round(self.llm_latency_ms, 2),
            "retrieval_latency_ms": round(self.retrieval_latency_ms, 2),
            "tool_latency_ms": round(self.tool_latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model_name": self.model_name,
            "prompt_version": self.prompt_version,
            "success": self.success,
            "error_message": self.error_message,
            "phoenix_trace_url": self.phoenix_trace_url,
        }
