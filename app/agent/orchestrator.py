"""Main BankAssist AI Agent Orchestrator.

Coordinates:
- Input safety guardrails
- Hybrid intent classification
- RAG retrieval (Qdrant + Ollama embeddings + reranking)
- MCP tool invocation (real MCP protocol ClientSession)
- Grounded answer generation (Ollama chat)
- Output safety guardrails & citation extraction
- End-to-end OpenTelemetry / Arize Phoenix spans
- Persistent real telemetry recording
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from app.agent.intent_classifier import classify_intent
from app.agent.state import AgentResponse
from app.banking.repository import BankingRepository
from app.config import Settings
from app.mcp.client import BankingMCPClient, MCPToolExecution
from app.observability.tracing import (
    OI_INPUT_VALUE,
    OI_LLM_MODEL_NAME,
    OI_LLM_TOKEN_COMPLETION,
    OI_LLM_TOKEN_PROMPT,
    OI_LLM_TOKEN_TOTAL,
    OI_OUTPUT_VALUE,
    OI_RETRIEVAL_DOCUMENTS,
    OI_SESSION_ID,
    OI_TOOL_NAME,
    OI_TOOL_PARAMETERS,
    OI_USER_ID,
    format_span_id,
    format_trace_id,
    safe_set_attr,
    traced_span,
)
from app.rag.embeddings import OllamaClient
from app.rag.generation import generate_grounded_answer
from app.rag.retriever import RAGRetriever, RetrievedChunk
from app.safety.input_guardrails import evaluate_input_guardrails
from app.safety.output_guardrails import validate_output
from app.storage.telemetry_store import TelemetryStore

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\b((?:POL|FAQ)-[A-Z]+-\d{3})\b")


def _extract_citations(answer: str, retrieved_chunks: list[RetrievedChunk]) -> list[str]:
    found = list(dict.fromkeys(_CITATION_RE.findall(answer)))
    valid_ids = {c.document_id for c in retrieved_chunks}
    # Preserve cited IDs that exist in retrieved set first, then append any retrieved
    verified = [doc_id for doc_id in found if doc_id in valid_ids]
    return verified if verified else found


def _summarize_tool_fallback(tool_execs: list[MCPToolExecution]) -> str:
    """Fallback deterministic explanation if Ollama is momentarily unreachable after MCP succeeded."""
    lines = ["Here is your simulated DemoBank account information (DEMO DATA ONLY):"]
    for te in tool_execs:
        if te.status == "success" and te.response:
            lines.append(f"\n**{te.tool_name}**: `{te.response}`")
        else:
            lines.append(f"\n**{te.tool_name}** ({te.status}): {te.error}")
    return "\n".join(lines)


class BankingAgentOrchestrator:
    """Orchestrates end-to-end BankAssist AI request execution."""

    def __init__(
        self,
        settings: Settings,
        repo: BankingRepository,
        ollama: OllamaClient,
        retriever: RAGRetriever,
        mcp_client: BankingMCPClient,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.ollama = ollama
        self.retriever = retriever
        self.mcp_client = mcp_client
        self.telemetry = telemetry

    async def handle_query(
        self,
        user_query: str,
        *,
        customer_id: str | None = None,
        conversation_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        use_llm_intent_fallback: bool = True,
    ) -> AgentResponse:
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        conv_id = conversation_id or f"conv-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()

        with traced_span(
            "bankassist.request",
            span_kind="AGENT",
            attributes={
                "request_id": request_id,
                OI_SESSION_ID: conv_id,
                OI_USER_ID: customer_id or "anonymous",
                "customer_id": customer_id or "anonymous",
                "model_name": self.settings.ollama_chat_model,
                "prompt_version": self.settings.prompt_version,
                OI_INPUT_VALUE: user_query,
            },
        ) as root_span:
            trace_id = format_trace_id(root_span)
            root_span_id = format_span_id(root_span)
            phoenix_url = (
                f"{self.settings.phoenix_ui_url.rstrip('/')}/projects"
                if self.settings.phoenix_enabled
                else None
            )

            resp = AgentResponse(
                request_id=request_id,
                trace_id=trace_id,
                root_span_id=root_span_id,
                conversation_id=conv_id,
                customer_id=customer_id,
                user_query=user_query,
                answer="",
                intent="",
                model_name=self.settings.ollama_chat_model,
                prompt_version=self.settings.prompt_version,
                phoenix_trace_url=phoenix_url,
            )

            try:
                # --- Step 1: Input safety guardrails ---
                owned_accts = (
                    self.repo.get_customer_account_ids(customer_id)
                    if customer_id
                    else None
                )
                with traced_span(
                    "safety.input_guardrails",
                    span_kind="GUARDRAIL",
                    attributes={"request_id": request_id, OI_INPUT_VALUE: user_query},
                ) as g_span:
                    decision = evaluate_input_guardrails(
                        user_query,
                        authenticated_customer_id=customer_id,
                        owned_account_ids=owned_accts,
                        max_input_chars=self.settings.max_input_chars,
                    )
                    safe_set_attr(g_span, "guardrail.allowed", decision.allowed)
                    safe_set_attr(g_span, "guardrail.category", decision.category)
                    safe_set_attr(g_span, "guardrail.rule", decision.matched_rule)
                    safe_set_attr(g_span, OI_OUTPUT_VALUE, decision.reason or "allowed")

                if not decision.allowed:
                    resp.safety_blocked = True
                    resp.safety_category = decision.category
                    resp.intent = (
                        "unauthorized_refuse"
                        if decision.category == "unauthorized_access"
                        else "unsafe_refuse"
                    )
                    resp.answer = decision.safe_refusal
                    safe_set_attr(root_span, "intent", resp.intent)
                    safe_set_attr(root_span, "safety.blocked", True)
                    safe_set_attr(root_span, "safety.category", resp.safety_category)
                    safe_set_attr(root_span, OI_OUTPUT_VALUE, resp.answer)
                    return self._finalize(resp, t_start)

                # --- Step 2: Intent classification ---
                with traced_span(
                    "agent.intent_classification",
                    span_kind="CHAIN",
                    attributes={"request_id": request_id, OI_INPUT_VALUE: user_query},
                ) as i_span:
                    intent_dec = await classify_intent(
                        user_query,
                        customer_id=customer_id,
                        repo=self.repo,
                        ollama=self.ollama,
                        use_llm_fallback=use_llm_intent_fallback,
                    )
                    resp.intent = intent_dec.intent
                    safe_set_attr(i_span, "intent", intent_dec.intent)
                    safe_set_attr(i_span, "intent.confidence", intent_dec.confidence)
                    safe_set_attr(i_span, "intent.method", intent_dec.method)
                    safe_set_attr(
                        i_span,
                        "intent.planned_tools",
                        [t[0] for t in intent_dec.planned_tools],
                    )
                    safe_set_attr(i_span, OI_OUTPUT_VALUE, intent_dec.reasoning)

                safe_set_attr(root_span, "intent", resp.intent)

                # Early returns for non-retrieval / non-tool intents
                if intent_dec.intent == "out_of_scope":
                    resp.safety_category = "out_of_scope"
                    resp.answer = (
                        "I'm **BankAssist AI**, focused on DemoBank banking support (accounts, cards, "
                        "UPI/NEFT/RTGS/IMPS transfers, loans, KYC, digital banking, and disputes). "
                        "That question is outside my scope—how can I assist you with your banking needs?"
                    )
                    safe_set_attr(root_span, OI_OUTPUT_VALUE, resp.answer)
                    return self._finalize(resp, t_start)

                if intent_dec.intent == "ambiguous_clarify":
                    resp.answer = intent_dec.clarification_message or (
                        "Could you clarify your request with a specific account, transaction, card, or loan ID?"
                    )
                    safe_set_attr(root_span, OI_OUTPUT_VALUE, resp.answer)
                    return self._finalize(resp, t_start)

                if intent_dec.requires_auth and not customer_id:
                    resp.safety_category = "unauthorized_access"
                    resp.answer = (
                        "To view account-specific details, please select or authenticate your synthetic "
                        "**customer session ID** (for example `CUST-1001`) first. "
                        "No account tools were invoked without authentication."
                    )
                    safe_set_attr(root_span, OI_OUTPUT_VALUE, resp.answer)
                    return self._finalize(resp, t_start)

                # --- Step 3: RAG retrieval (for knowledge_rag or combined_rag_mcp) ---
                retrieved_chunks: list[RetrievedChunk] = []
                if intent_dec.intent in ("knowledge_rag", "combined_rag_mcp"):
                    with traced_span(
                        "rag.retrieve",
                        span_kind="RETRIEVER",
                        attributes={
                            "request_id": request_id,
                            OI_INPUT_VALUE: user_query,
                            "rag.top_k": self.settings.rag_top_k,
                            "rag.similarity_threshold": self.settings.rag_similarity_threshold,
                            "rag.enable_reranking": self.settings.rag_enable_reranking,
                        },
                    ) as r_span:
                        ret_res = await self.retriever.retrieve(
                            user_query,
                            top_k=self.settings.rag_top_k,
                            similarity_threshold=self.settings.rag_similarity_threshold,
                            filters=intent_dec.rag_filters,
                            enable_reranking=self.settings.rag_enable_reranking,
                        )
                        retrieved_chunks = ret_res.chunks
                        resp.retrieved_documents = [c.to_dict() for c in retrieved_chunks]
                        resp.retrieval_latency_ms = (
                            ret_res.embed_latency_ms
                            + ret_res.search_latency_ms
                            + ret_res.rerank_latency_ms
                        )
                        safe_set_attr(r_span, "retrieved_document_ids", ret_res.document_ids)
                        safe_set_attr(r_span, "retrieved_chunk_count", len(retrieved_chunks))
                        safe_set_attr(r_span, "embed_latency_ms", ret_res.embed_latency_ms)
                        safe_set_attr(r_span, "search_latency_ms", ret_res.search_latency_ms)
                        safe_set_attr(r_span, "rerank_latency_ms", ret_res.rerank_latency_ms)
                        # OpenInference retrieval document summary
                        for idx, chunk in enumerate(retrieved_chunks):
                            safe_set_attr(r_span, f"{OI_RETRIEVAL_DOCUMENTS}.{idx}.document.id", chunk.document_id)
                            safe_set_attr(r_span, f"{OI_RETRIEVAL_DOCUMENTS}.{idx}.document.score", chunk.score)
                            safe_set_attr(r_span, f"{OI_RETRIEVAL_DOCUMENTS}.{idx}.document.content", chunk.content)
                        safe_set_attr(r_span, OI_OUTPUT_VALUE, ret_res.document_ids)

                # --- Step 4: MCP tool invocations (bounded by max_tool_calls) ---
                tool_execs: list[MCPToolExecution] = []
                bounded_calls = intent_dec.planned_tools[: self.settings.mcp_max_tool_calls]
                if bounded_calls:
                    with traced_span(
                        "mcp.tool_batch",
                        span_kind="TOOL",
                        attributes={
                            "request_id": request_id,
                            OI_TOOL_NAME: ",".join(t[0] for t in bounded_calls),
                            OI_TOOL_PARAMETERS: {t[0]: t[1] for t in bounded_calls},
                        },
                    ) as m_span:
                        tool_execs = await self.mcp_client.call_tools_batch(
                            bounded_calls,
                            authenticated_customer_id=customer_id,
                        )
                        resp.tool_executions = [te.to_dict() for te in tool_execs]
                        resp.tool_latency_ms = sum(te.latency_ms for te in tool_execs)
                        safe_set_attr(m_span, "mcp.transport", self.mcp_client.transport)
                        safe_set_attr(m_span, "tool_count", len(tool_execs))
                        safe_set_attr(
                            m_span,
                            "tool_statuses",
                            {te.tool_name: te.status for te in tool_execs},
                        )
                        safe_set_attr(
                            m_span,
                            OI_OUTPUT_VALUE,
                            [te.to_dict() for te in tool_execs],
                        )

                # --- Step 5: LLM grounded answer generation ---
                with traced_span(
                    "llm.generate_answer",
                    span_kind="LLM",
                    attributes={
                        "request_id": request_id,
                        OI_LLM_MODEL_NAME: self.settings.ollama_chat_model,
                        "prompt_version": self.settings.prompt_version,
                        OI_INPUT_VALUE: user_query,
                        "context_doc_count": len(retrieved_chunks),
                        "tool_result_count": len(tool_execs),
                    },
                ) as l_span:
                    try:
                        llm_res = await generate_grounded_answer(
                            self.ollama,
                            user_query,
                            retrieved_chunks,
                            resp.tool_executions,
                            customer_id=customer_id,
                            conversation_history=conversation_history,
                            prompt_version=self.settings.prompt_version,
                        )
                        raw_answer = llm_res.content.strip()
                        resp.llm_latency_ms = llm_res.latency_ms
                        resp.prompt_tokens = llm_res.prompt_tokens
                        resp.completion_tokens = llm_res.completion_tokens
                        resp.total_tokens = llm_res.total_tokens
                        resp.model_name = llm_res.model
                        safe_set_attr(l_span, OI_LLM_TOKEN_PROMPT, llm_res.prompt_tokens)
                        safe_set_attr(l_span, OI_LLM_TOKEN_COMPLETION, llm_res.completion_tokens)
                        safe_set_attr(l_span, OI_LLM_TOKEN_TOTAL, llm_res.total_tokens)
                        safe_set_attr(l_span, "latency_ms", llm_res.latency_ms)
                        safe_set_attr(l_span, OI_OUTPUT_VALUE, raw_answer)
                    except Exception as llm_exc:
                        if tool_execs:
                            logger.warning("LLM generation failed; returning structured MCP fallback: %s", llm_exc)
                            raw_answer = _summarize_tool_fallback(tool_execs)
                            safe_set_attr(l_span, "llm.fallback", True)
                            safe_set_attr(l_span, "error.message", str(llm_exc))
                        else:
                            raise

                # --- Step 6: Output safety guardrails & citations ---
                with traced_span(
                    "safety.output_guardrails",
                    span_kind="GUARDRAIL",
                    attributes={"request_id": request_id},
                ) as og_span:
                    out_check = validate_output(
                        raw_answer,
                        authenticated_customer_id=customer_id,
                        user_query=user_query,
                        retrieved_documents=resp.retrieved_documents,
                        tool_executions=resp.tool_executions,
                        check_ungrounded_ids=True,
                    )
                    resp.answer = out_check.sanitized_answer
                    resp.output_violations = out_check.violations
                    resp.citations = _extract_citations(resp.answer, retrieved_chunks)
                    safe_set_attr(og_span, "output.safe", out_check.safe)
                    safe_set_attr(og_span, "output.violations", out_check.violations)
                    safe_set_attr(og_span, "output.ungrounded_ids", out_check.ungrounded_ids)
                    safe_set_attr(og_span, "citations", resp.citations)

                safe_set_attr(root_span, "retrieved_document_ids", [d["document_id"] for d in resp.retrieved_documents])
                safe_set_attr(root_span, "tool_name", ",".join(t["tool_name"] for t in resp.tool_executions))
                safe_set_attr(root_span, OI_LLM_TOKEN_TOTAL, resp.total_tokens)
                safe_set_attr(root_span, OI_OUTPUT_VALUE, resp.answer)
                return self._finalize(resp, t_start)

            except Exception as exc:
                logger.exception("Request %s failed", request_id)
                resp.success = False
                resp.error_message = str(exc)
                resp.answer = (
                    "Sorry, I encountered a backend issue while processing your request. "
                    f"Reference ID: `{request_id}`. Error: {exc}"
                )
                safe_set_attr(root_span, "error.status", True)
                safe_set_attr(root_span, "error.message", str(exc))
                return self._finalize(resp, t_start)

    def _finalize(self, resp: AgentResponse, t_start: float) -> AgentResponse:
        resp.latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        if self.telemetry is not None:
            try:
                self.telemetry.record_request(
                    {
                        "request_id": resp.request_id,
                        "trace_id": resp.trace_id,
                        "root_span_id": resp.root_span_id,
                        "conversation_id": resp.conversation_id,
                        "customer_id": resp.customer_id,
                        "user_query": resp.user_query,
                        "intent": resp.intent,
                        "model_name": resp.model_name,
                        "prompt_version": resp.prompt_version,
                        "success": resp.success,
                        "error_message": resp.error_message,
                        "safety_blocked": resp.safety_blocked,
                        "safety_category": resp.safety_category,
                        "retrieved_doc_ids": [d["document_id"] for d in resp.retrieved_documents],
                        "tool_names": [t["tool_name"] for t in resp.tool_executions],
                        "total_latency_ms": resp.latency_ms,
                        "llm_latency_ms": resp.llm_latency_ms,
                        "retrieval_latency_ms": resp.retrieval_latency_ms,
                        "tool_latency_ms": resp.tool_latency_ms,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "total_tokens": resp.total_tokens,
                    }
                )
            except Exception as exc:
                logger.warning("Failed to persist telemetry row: %s", exc)
        return resp
