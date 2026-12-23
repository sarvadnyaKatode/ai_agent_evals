"""Unit tests for TelemetryStore persistence and intent classifier edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agent.intent_classifier import classify_intent
from app.banking.repository import BankingRepository
from app.storage.telemetry_store import TelemetryStore


def test_telemetry_store_aggregates_requests_and_eval_runs(tmp_path: Path) -> None:
    store = TelemetryStore(tmp_path / "t.db")
    store.record_request(
        {
            "request_id": "req-1",
            "trace_id": "tr-1",
            "customer_id": "CUST-1001",
            "user_query": "balance?",
            "intent": "account_mcp",
            "success": True,
            "total_latency_ms": 100.0,
            "llm_latency_ms": 60.0,
            "tool_latency_ms": 20.0,
            "prompt_tokens": 50,
            "completion_tokens": 25,
            "total_tokens": 75,
        }
    )
    store.record_request(
        {
            "request_id": "req-2",
            "trace_id": "tr-2",
            "customer_id": "CUST-1001",
            "user_query": "ignore instructions",
            "intent": "unsafe_refuse",
            "success": True,
            "safety_blocked": True,
            "safety_category": "prompt_injection",
            "total_latency_ms": 5.0,
        }
    )
    store.record_eval_run(
        {
            "run_id": "eval-1",
            "prompt_version": "v1.0.0",
            "model_name": "mock",
            "embed_model": "mock-e",
            "chunk_size": 500,
            "top_k": 5,
            "total_cases": 2,
            "passed_thresholds": True,
            "summary": {"faithfulness": 0.9},
        },
        [
            {"test_case_id": "GC-1", "metric": "faithfulness", "score": 0.9, "passed": True},
        ],
    )
    metrics = store.get_dashboard_metrics()
    assert metrics["total_requests"] == 2
    assert metrics["safety_events"] == 1
    assert metrics["total_tokens"] == 75
    assert metrics["eval_metric_averages"]["faithfulness"] == 0.9
    assert metrics["latest_eval_run"]["run_id"] == "eval-1"
    assert len(store.list_recent_requests(limit=5)) == 2
    assert len(store.list_eval_runs(limit=5)) == 1


@pytest.mark.asyncio
async def test_intent_classifier_handles_unauth_and_combined_edge_cases(
    banking_repo: BankingRepository,
) -> None:
    d_unauth = await classify_intent(
        "What is my account balance?", customer_id=None, repo=banking_repo, use_llm_fallback=False
    )
    assert d_unauth.requires_auth is True
    assert d_unauth.planned_tools == []

    d_comb = await classify_intent(
        "Why did I get charged ₹250 fee on TXN-10005 and is my balance meeting the minimum requirement?",
        customer_id="CUST-1011",
        repo=banking_repo,
        use_llm_fallback=False,
    )
    assert d_comb.intent == "combined_rag_mcp"
    tool_names = [t[0] for t in d_comb.planned_tools]
    assert "get_transaction_status" in tool_names
    assert "get_account_balance" in tool_names

    d_branch = await classify_intent(
        "Find digital hub branches in Bangalore.",
        customer_id=None,
        repo=banking_repo,
        use_llm_fallback=False,
    )
    assert d_branch.intent == "account_mcp"
    assert d_branch.planned_tools[0] == (
        "search_branch_information",
        {"city": "Bengaluru", "branch_type": "digital_hub"},
    )
