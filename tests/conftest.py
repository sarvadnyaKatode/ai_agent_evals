"""Shared deterministic fixtures for BankAssist AI tests (no live Ollama/Qdrant required)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.agent.orchestrator import BankingAgentOrchestrator
from app.banking.repository import BankingRepository
from app.config import Settings
from app.mcp.client import BankingMCPClient, MCPHealthStatus, MCPToolExecution
from app.rag.embeddings import OllamaChatResult, OllamaValidationResult
from app.rag.retriever import RetrievalResult, RetrievedChunk
from app.storage.telemetry_store import TelemetryStore


class MockOllamaClient:
    def __init__(self, chat_reply: str | None = None) -> None:
        self.chat_model = "mock-chat"
        self.embed_model = "mock-embed"
        self.chat_reply = chat_reply
        self.calls: list[list[dict[str, str]]] = []

    async def validate_startup(self) -> OllamaValidationResult:
        return OllamaValidationResult(
            reachable=True,
            available_models=["mock-chat", "mock-embed"],
            chat_model_ready=True,
            embed_model_ready=True,
            embedding_dimension=768,
            errors=[],
        )

    async def embed_text(self, text: str, model: str | None = None) -> list[float]:
        return [0.01] * 8

    async def embed_batch(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        return [[0.01] * 8 for _ in texts]

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        format_json: bool = False,
        max_tokens: int | None = None,
    ) -> OllamaChatResult:
        self.calls.append(messages)
        if self.chat_reply is not None:
            reply = self.chat_reply
        else:
            last_user = messages[-1].get("content", "") if messages else ""
            if "No sufficiently relevant policy documents were retrieved." in last_user:
                reply = "Here is the simulated DemoBank account data returned by the authorized tool."
            else:
                reply = "Standard Savings Account MAB is ₹5,000 [POL-SAV-001]."
        return OllamaChatResult(
            content=reply,
            model=model or self.chat_model,
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
            latency_ms=42.5,
        )


class MockRetriever:
    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or [
            RetrievedChunk(
                chunk_id="POL-SAV-001::chunk-0",
                document_id="POL-SAV-001",
                title="Savings Account Minimum Balance Policy",
                category="savings_account",
                source_type="policy",
                content="[SYNTHETIC DEMO POLICY] Standard Savings Accounts require ₹5,000 MAB.",
                score=0.91,
                vector_score=0.88,
                rerank_score=0.91,
            ),
            RetrievedChunk(
                chunk_id="POL-UPI-003::chunk-0",
                document_id="POL-UPI-003",
                title="UPI on Credit Line Convenience Fee",
                category="upi",
                source_type="fee_schedule",
                content="[SYNTHETIC DEMO POLICY] UPI-on-Credit-Line merchant payments above ₹2,000 attract ₹18.00 fee.",
                score=0.89,
                vector_score=0.86,
                rerank_score=0.89,
            ),
        ]

    async def health_check(self) -> dict[str, Any]:
        return {"reachable": True, "collection": "test_col", "collection_exists": True, "points_count": 54}

    async def retrieve(self, query: str, **kwargs: Any) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            chunks=self.chunks[: kwargs.get("top_k", 5)],
            embed_latency_ms=10.0,
            search_latency_ms=5.0,
            rerank_latency_ms=1.0,
        )


class MockMCPClient:
    def __init__(self, repo: BankingRepository) -> None:
        self.transport = "mock-stdio"
        self.repo = repo

    async def health_check(self) -> MCPHealthStatus:
        return MCPHealthStatus(healthy=True, transport=self.transport, available_tools=["get_account_balance"])

    async def call_tools_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        authenticated_customer_id: str | None = None,
    ) -> list[MCPToolExecution]:
        from app.banking.authorization import AuthContext

        ctx = AuthContext(customer_id=authenticated_customer_id)
        out: list[MCPToolExecution] = []
        for name, args in calls:
            try:
                if name == "get_account_balance":
                    data = self.repo.get_account_balance(ctx, args["customer_id"], args["account_id"])
                elif name == "get_customer_profile":
                    data = self.repo.get_customer_profile(ctx, args["customer_id"])
                elif name == "get_recent_transactions":
                    data = self.repo.get_recent_transactions(
                        ctx, args["customer_id"], args["account_id"], args.get("limit", 5)
                    )
                elif name == "get_transaction_status":
                    data = self.repo.get_transaction_status(ctx, args["customer_id"], args["transaction_id"])
                elif name == "get_card_status":
                    data = self.repo.get_card_status(ctx, args["customer_id"], args["card_id"])
                elif name == "get_loan_application_status":
                    data = self.repo.get_loan_application_status(ctx, args["customer_id"], args["loan_id"])
                elif name == "search_branch_information":
                    data = self.repo.search_branch_information(args["city"], args.get("branch_type"))
                elif name == "create_service_request":
                    data = self.repo.create_service_request(
                        ctx, args["customer_id"], args["category"], args["description"], args.get("priority", "medium")
                    )
                else:
                    out.append(
                        MCPToolExecution(tool_name=name, arguments=args, status="error", error="Unknown tool")
                    )
                    continue
                out.append(
                    MCPToolExecution(
                        tool_name=name,
                        arguments=args,
                        status="success",
                        response=data,
                        latency_ms=12.0,
                        transport=self.transport,
                    )
                )
            except Exception as exc:
                out.append(
                    MCPToolExecution(
                        tool_name=name,
                        arguments=args,
                        status="denied",
                        error=str(exc),
                        latency_ms=5.0,
                        transport=self.transport,
                    )
                )
        return out


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        phoenix_enabled=False,
        data_dir="data",
        runtime_db_path=str(tmp_path / "telemetry.db"),
    )


@pytest.fixture
def banking_repo() -> BankingRepository:
    repo = BankingRepository(data_dir="data")
    repo.load()
    return repo


@pytest.fixture
def mock_orchestrator(test_settings: Settings, banking_repo: BankingRepository) -> BankingAgentOrchestrator:
    telemetry = TelemetryStore(test_settings.runtime_db_path)
    return BankingAgentOrchestrator(
        settings=test_settings,
        repo=banking_repo,
        ollama=MockOllamaClient(),  # type: ignore[arg-type]
        retriever=MockRetriever(),  # type: ignore[arg-type]
        mcp_client=MockMCPClient(banking_repo),  # type: ignore[arg-type]
        telemetry=telemetry,
    )


@pytest.fixture
def real_mcp_client() -> BankingMCPClient:
    return BankingMCPClient(
        transport="stdio",
        data_dir="data",
        timeout_seconds=15.0,
        max_retries=1,
    )
