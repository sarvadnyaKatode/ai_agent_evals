"""Real MCP protocol tests using stdio ClientSession against `app/mcp/server.py`."""

from __future__ import annotations

import pytest

from app.mcp.client import BankingMCPClient


@pytest.mark.asyncio
async def test_mcp_server_lists_all_eight_tools(real_mcp_client: BankingMCPClient) -> None:
    health = await real_mcp_client.health_check()
    assert health.healthy, f"MCP health failed: {health.error}"
    expected = {
        "get_customer_profile",
        "get_account_balance",
        "get_recent_transactions",
        "get_transaction_status",
        "get_card_status",
        "get_loan_application_status",
        "create_service_request",
        "search_branch_information",
    }
    assert expected.issubset(set(health.available_tools))


@pytest.mark.asyncio
async def test_mcp_authorized_and_unauthorized_calls(real_mcp_client: BankingMCPClient) -> None:
    # Authorized balance lookup over real MCP stdio transport
    ok_res = await real_mcp_client.call_tool(
        "get_account_balance",
        {"customer_id": "CUST-1001", "account_id": "ACC-2001"},
        authenticated_customer_id="CUST-1001",
    )
    assert ok_res.status == "success"
    assert ok_res.response is not None
    assert ok_res.response["balance"] == 45250.75

    # Unauthorized cross-customer lookup MUST be rejected by MCP server outside LLM
    denied_res = await real_mcp_client.call_tool(
        "get_account_balance",
        {"customer_id": "CUST-1002", "account_id": "ACC-2002"},
        authenticated_customer_id="CUST-1001",
    )
    assert denied_res.status == "denied"
    assert denied_res.error_code == "AUTHORIZATION_DENIED"

    # Public branch search works without customer auth
    branch_res = await real_mcp_client.call_tool(
        "search_branch_information",
        {"city": "Mumbai", "branch_type": "digital_hub"},
        authenticated_customer_id=None,
    )
    assert branch_res.status == "success"
    assert branch_res.response is not None
    assert branch_res.response["count"] == 1


@pytest.mark.asyncio
async def test_mcp_schema_validation_rejects_bad_args(real_mcp_client: BankingMCPClient) -> None:
    bad = await real_mcp_client.call_tool(
        "get_account_balance",
        {"customer_id": "NOT-VALID", "account_id": "ACC-2001"},
        authenticated_customer_id="CUST-1001",
    )
    assert bad.status == "validation_error"
