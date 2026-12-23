"""FastAPI endpoint tests using httpx AsyncClient with mocked dependencies."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.agent.orchestrator import BankingAgentOrchestrator
from app.banking.repository import BankingRepository
from app.config import Settings
from app.main import create_app
from app.safety.input_guardrails import SlidingWindowRateLimiter
from app.storage.telemetry_store import TelemetryStore
from tests.conftest import MockMCPClient, MockOllamaClient, MockRetriever


@pytest.mark.asyncio
async def test_api_health_chat_customers_metrics(
    test_settings: Settings,
    banking_repo: BankingRepository,
    mock_orchestrator: BankingAgentOrchestrator,
) -> None:
    app = create_app()
    app.state.settings = test_settings
    app.state.repo = banking_repo
    app.state.ollama = MockOllamaClient()
    app.state.retriever = MockRetriever()
    app.state.mcp_client = MockMCPClient(banking_repo)
    app.state.telemetry = mock_orchestrator.telemetry or TelemetryStore(test_settings.runtime_db_path)
    app.state.orchestrator = mock_orchestrator
    app.state.rate_limiter = SlidingWindowRateLimiter(60)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["is_synthetic_demo"] is True

        c = await client.get("/api/customers")
        assert c.status_code == 200
        assert len(c.json()["customers"]) >= 15

        chat = await client.post(
            "/api/chat",
            json={"message": "What is my account balance?", "customer_id": "CUST-1001"},
        )
        assert chat.status_code == 200
        data = chat.json()
        assert data["intent"] == "account_mcp"
        assert data["tool_executions"][0]["tool_name"] == "get_account_balance"

        metrics = await client.get("/api/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["total_requests"] >= 1

        traces = await client.get("/api/traces")
        assert traces.status_code == 200
        assert len(traces.json()["traces"]) >= 1

        runs = await client.get("/api/eval-runs")
        assert runs.status_code == 200
        assert "runs" in runs.json()

        # Input validation error (empty message)
        bad_req = await client.post("/api/chat", json={"message": ""})
        assert bad_req.status_code == 422

        # Rate limiter enforcement (429)
        app.state.rate_limiter = SlidingWindowRateLimiter(1)
        ok_rl = await client.post("/api/chat", json={"message": "What is UPI?", "customer_id": "RL-TEST"})
        assert ok_rl.status_code == 200
        blocked_rl = await client.post("/api/chat", json={"message": "What is UPI?", "customer_id": "RL-TEST"})
        assert blocked_rl.status_code == 429
