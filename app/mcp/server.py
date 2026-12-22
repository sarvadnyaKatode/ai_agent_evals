"""BankAssist AI MCP Server (Model Context Protocol v2 / MCPServer).

Exposes simulated DemoBank banking operations as strictly typed MCP tools over
either `stdio` (default, subprocess transport) or `streamable-http` transport.

Authorization is enforced OUTSIDE the LLM using the server's trusted session
context (`BANKASSIST_AUTH_CUSTOMER_ID` environment variable in stdio mode, or
optional request-bound context override in tests).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as a standalone script
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mcp.server.mcpserver import MCPServer  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.banking.authorization import AuthContext, AuthorizationError  # noqa: E402
from app.banking.repository import BankingRepository, ResourceNotFoundError  # noqa: E402
from app.mcp.tools.banking_tools import (  # noqa: E402
    CreateServiceRequestInput,
    GetAccountBalanceInput,
    GetCardStatusInput,
    GetCustomerProfileInput,
    GetLoanStatusInput,
    GetRecentTransactionsInput,
    GetTransactionStatusInput,
    SearchBranchInfoInput,
)


def _get_repo() -> BankingRepository:
    data_dir = os.environ.get("DATA_DIR", "data")
    repo = BankingRepository(data_dir=data_dir)
    repo.load()
    return repo


def _get_auth_context() -> AuthContext:
    """Resolve authenticated customer session strictly from trusted server env."""
    cid = os.environ.get("BANKASSIST_AUTH_CUSTOMER_ID", "").strip() or None
    role = os.environ.get("BANKASSIST_AUTH_ROLE", "customer").strip() or "customer"
    return AuthContext(customer_id=cid, role=role)


def _error_payload(code: str, message: str) -> str:
    return json.dumps({"ok": False, "error_code": code, "error": message})


def _ok_payload(data: dict[str, Any]) -> str:
    return json.dumps({"ok": True, "data": data}, default=str)


def build_mcp_server(repo: BankingRepository | None = None) -> MCPServer:
    """Construct the BankAssist MCPServer with all 8 banking tools."""
    repository = repo or _get_repo()
    mcp = MCPServer(
        name="bankassist-banking-mcp",
        version="1.0.0",
        instructions=(
            "DemoBank simulated banking tools (SYNTHETIC DATA ONLY). "
            "No real money movement, card blocking, or credential access is permitted. "
            "All customer-scoped tools enforce session ownership authorization."
        ),
    )

    @mcp.tool(name="get_customer_profile")
    def get_customer_profile(customer_id: str) -> str:
        """Retrieve authorized synthetic customer profile, KYC status, and owned entity IDs."""
        try:
            args = GetCustomerProfileInput(customer_id=customer_id)
            data = repository.get_customer_profile(_get_auth_context(), args.customer_id)
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="get_account_balance")
    def get_account_balance(customer_id: str, account_id: str) -> str:
        """Retrieve current, available, and minimum balance for an authorized synthetic account."""
        try:
            args = GetAccountBalanceInput(customer_id=customer_id, account_id=account_id)
            data = repository.get_account_balance(
                _get_auth_context(), args.customer_id, args.account_id
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="get_recent_transactions")
    def get_recent_transactions(customer_id: str, account_id: str, limit: int = 5) -> str:
        """Retrieve recent synthetic transactions (1-25) for an authorized account."""
        try:
            args = GetRecentTransactionsInput(
                customer_id=customer_id, account_id=account_id, limit=limit
            )
            data = repository.get_recent_transactions(
                _get_auth_context(), args.customer_id, args.account_id, args.limit
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="get_transaction_status")
    def get_transaction_status(customer_id: str, transaction_id: str) -> str:
        """Retrieve status, amount, fee, and notes for an authorized transaction ID."""
        try:
            args = GetTransactionStatusInput(
                customer_id=customer_id, transaction_id=transaction_id
            )
            data = repository.get_transaction_status(
                _get_auth_context(), args.customer_id, args.transaction_id
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="get_card_status")
    def get_card_status(customer_id: str, card_id: str) -> str:
        """Retrieve status and masked card number (no CVV/PIN/PAN) for an authorized card."""
        try:
            args = GetCardStatusInput(customer_id=customer_id, card_id=card_id)
            data = repository.get_card_status(
                _get_auth_context(), args.customer_id, args.card_id
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="get_loan_application_status")
    def get_loan_application_status(customer_id: str, loan_id: str) -> str:
        """Retrieve synthetic loan application status and pending documents after ownership check."""
        try:
            args = GetLoanStatusInput(customer_id=customer_id, loan_id=loan_id)
            data = repository.get_loan_application_status(
                _get_auth_context(), args.customer_id, args.loan_id
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="create_service_request")
    def create_service_request(
        customer_id: str,
        category: str,
        description: str,
        priority: str = "medium",
    ) -> str:
        """Create a simulated customer support service request ticket (no financial changes)."""
        try:
            args = CreateServiceRequestInput(
                customer_id=customer_id,
                category=category,  # type: ignore[arg-type]
                description=description,
                priority=priority,  # type: ignore[arg-type]
            )
            data = repository.create_service_request(
                _get_auth_context(),
                args.customer_id,
                args.category,
                args.description,
                args.priority,
            )
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))
        except AuthorizationError as exc:
            return _error_payload("AUTHORIZATION_DENIED", str(exc))
        except ResourceNotFoundError as exc:
            return _error_payload("NOT_FOUND", str(exc))

    @mcp.tool(name="search_branch_information")
    def search_branch_information(city: str, branch_type: str | None = None) -> str:
        """Search public synthetic DemoBank branch details by city and optional branch_type."""
        try:
            args = SearchBranchInfoInput(city=city, branch_type=branch_type)  # type: ignore[arg-type]
            data = repository.search_branch_information(args.city, args.branch_type)
            return _ok_payload(data)
        except ValidationError as exc:
            return _error_payload("VALIDATION_ERROR", str(exc))

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BankAssist AI MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
    )
    parser.add_argument("--host", default=os.environ.get("MCP_SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCP_SERVER_PORT", "8765")))
    args = parser.parse_args()

    server = build_mcp_server()
    if args.transport == "streamable-http":
        import uvicorn

        app = server.streamable_http_app(host=args.host)
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
