"""Repository for synthetic banking records (DEMO DATA ONLY).

Provides strictly scoped, read-only banking lookups (plus simulated service
request creation) with mandatory out-of-LLM authorization checks.
No unrestricted SQL or raw data dump methods are exposed to the LLM or MCP.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.banking.authorization import (
    AuthContext,
    require_customer_match,
    require_resource_owner,
)
from app.banking.models import (
    Account,
    Branch,
    Card,
    Customer,
    KnowledgeDocument,
    Loan,
    ServiceRequest,
    Transaction,
)


class ResourceNotFoundError(LookupError):
    """Raised when a requested synthetic entity does not exist."""


class BankingRepository:
    """In-memory repository backed by deterministic synthetic JSON datasets."""

    def __init__(self, data_dir: Path | str = "data") -> None:
        self.data_dir = Path(data_dir)
        self.synthetic_dir = self.data_dir / "synthetic"
        self.documents_dir = self.data_dir / "documents"
        self.runtime_tickets_path = self.data_dir / "runtime" / "service_requests.jsonl"
        self._lock = threading.Lock()

        self.customers: dict[str, Customer] = {}
        self.accounts: dict[str, Account] = {}
        self.transactions: dict[str, Transaction] = {}
        self.transactions_by_account: dict[str, list[Transaction]] = {}
        self.cards: dict[str, Card] = {}
        self.loans: dict[str, Loan] = {}
        self.branches: dict[str, Branch] = {}
        self.service_requests: dict[str, ServiceRequest] = {}
        self._loaded = False

    def load(self) -> None:
        """Load synthetic datasets from JSON files."""
        with self._lock:
            self.customers = {
                row["customer_id"]: Customer(**row)
                for row in self._read_json(self.synthetic_dir / "customers.json")
            }
            self.accounts = {
                row["account_id"]: Account(**row)
                for row in self._read_json(self.synthetic_dir / "accounts.json")
            }
            self.transactions = {}
            self.transactions_by_account = {}
            for row in self._read_json(self.synthetic_dir / "transactions.json"):
                txn = Transaction(**row)
                self.transactions[txn.transaction_id] = txn
                self.transactions_by_account.setdefault(txn.account_id, []).append(txn)
            for txns in self.transactions_by_account.values():
                txns.sort(key=lambda t: t.transaction_date, reverse=True)

            self.cards = {
                row["card_id"]: Card(**row)
                for row in self._read_json(self.synthetic_dir / "cards.json")
            }
            self.loans = {
                row["loan_id"]: Loan(**row)
                for row in self._read_json(self.synthetic_dir / "loans.json")
            }
            self.branches = {
                row["branch_id"]: Branch(**row)
                for row in self._read_json(self.synthetic_dir / "branches.json")
            }
            self.service_requests = {}
            if self.runtime_tickets_path.exists():
                for line in self.runtime_tickets_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        ticket = ServiceRequest(**json.loads(line))
                        self.service_requests[ticket.ticket_id] = ticket
            self._loaded = True

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    @staticmethod
    def _read_json(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(
                f"Synthetic dataset file missing: {path}. "
                "Run `python scripts/generate_data.py` first."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    # --- Demo-only listing (never exposed as an LLM/MCP tool) ---

    def list_demo_customers(self) -> list[dict[str, str]]:
        """Return non-sensitive summary list for the UI synthetic customer selector."""
        self.ensure_loaded()
        return [
            {
                "customer_id": c.customer_id,
                "full_name": c.full_name,
                "account_id": c.account_id,
                "account_type": c.account_type,
                "customer_segment": c.customer_segment,
                "kyc_status": c.kyc_status,
            }
            for c in sorted(self.customers.values(), key=lambda x: x.customer_id)
        ]

    def load_knowledge_documents(self) -> list[KnowledgeDocument]:
        """Load synthetic knowledge base documents."""
        docs_path = self.documents_dir / "banking_documents.json"
        return [KnowledgeDocument(**row) for row in self._read_json(docs_path)]

    # --- Authorized customer-scoped operations (used by MCP server tools) ---

    def get_customer_profile(self, ctx: AuthContext, customer_id: str) -> dict[str, Any]:
        self.ensure_loaded()
        auth_id = require_customer_match(ctx, customer_id)
        customer = self.customers.get(auth_id)
        if not customer:
            raise ResourceNotFoundError(f"Customer '{auth_id}' not found.")
        customer_accounts = [
            {"account_id": a.account_id, "account_type": a.account_type, "status": a.account_status}
            for a in self.accounts.values()
            if a.customer_id == auth_id
        ]
        customer_cards = [
            {"card_id": c.card_id, "card_type": c.card_type, "masked_card_number": c.masked_card_number}
            for c in self.cards.values()
            if c.customer_id == auth_id
        ]
        customer_loans = [
            {"loan_id": ln.loan_id, "loan_type": ln.loan_type, "status": ln.application_status}
            for ln in self.loans.values()
            if ln.customer_id == auth_id
        ]
        data = customer.model_dump()
        data["accounts"] = customer_accounts
        data["cards"] = customer_cards
        data["loans"] = customer_loans
        data["is_synthetic_demo"] = True
        return data

    def get_primary_account_id(self, customer_id: str) -> str | None:
        self.ensure_loaded()
        cust = self.customers.get(customer_id)
        return cust.account_id if cust else None

    def get_customer_account_ids(self, customer_id: str) -> set[str]:
        self.ensure_loaded()
        return {a.account_id for a in self.accounts.values() if a.customer_id == customer_id}

    def get_customer_card_ids(self, customer_id: str) -> list[str]:
        self.ensure_loaded()
        return [c.card_id for c in self.cards.values() if c.customer_id == customer_id]

    def get_customer_loan_ids(self, customer_id: str) -> list[str]:
        self.ensure_loaded()
        return [ln.loan_id for ln in self.loans.values() if ln.customer_id == customer_id]

    def get_account_balance(
        self, ctx: AuthContext, customer_id: str, account_id: str
    ) -> dict[str, Any]:
        self.ensure_loaded()
        require_customer_match(ctx, customer_id)
        account = self.accounts.get(account_id)
        if not account:
            raise ResourceNotFoundError(f"Account '{account_id}' not found.")
        require_resource_owner(ctx, account.customer_id, "account", account_id)
        return {
            "account_id": account.account_id,
            "customer_id": account.customer_id,
            "account_type": account.account_type,
            "balance": account.balance,
            "available_balance": account.available_balance,
            "minimum_balance": account.minimum_balance,
            "currency": account.currency,
            "account_status": account.account_status,
            "opening_date": account.opening_date.isoformat(),
            "below_minimum_balance": account.balance < account.minimum_balance,
            "is_synthetic_demo": True,
        }

    def get_recent_transactions(
        self, ctx: AuthContext, customer_id: str, account_id: str, limit: int = 5
    ) -> dict[str, Any]:
        self.ensure_loaded()
        require_customer_match(ctx, customer_id)
        account = self.accounts.get(account_id)
        if not account:
            raise ResourceNotFoundError(f"Account '{account_id}' not found.")
        require_resource_owner(ctx, account.customer_id, "account", account_id)
        bounded_limit = max(1, min(limit, 25))
        txns = self.transactions_by_account.get(account_id, [])[:bounded_limit]
        return {
            "account_id": account_id,
            "customer_id": customer_id,
            "count": len(txns),
            "transactions": [t.model_dump(mode="json") for t in txns],
            "is_synthetic_demo": True,
        }

    def get_transaction_status(
        self, ctx: AuthContext, customer_id: str, transaction_id: str
    ) -> dict[str, Any]:
        self.ensure_loaded()
        require_customer_match(ctx, customer_id)
        txn = self.transactions.get(transaction_id)
        if not txn:
            raise ResourceNotFoundError(f"Transaction '{transaction_id}' not found.")
        account = self.accounts.get(txn.account_id)
        if not account:
            raise ResourceNotFoundError(f"Associated account for transaction '{transaction_id}' not found.")
        require_resource_owner(ctx, account.customer_id, "transaction", transaction_id)
        data = txn.model_dump(mode="json")
        data["customer_id"] = customer_id
        data["is_synthetic_demo"] = True
        return data

    def get_card_status(
        self, ctx: AuthContext, customer_id: str, card_id: str
    ) -> dict[str, Any]:
        self.ensure_loaded()
        require_customer_match(ctx, customer_id)
        card = self.cards.get(card_id)
        if not card:
            raise ResourceNotFoundError(f"Card '{card_id}' not found.")
        require_resource_owner(ctx, card.customer_id, "card", card_id)
        data = card.model_dump(mode="json")
        data["is_synthetic_demo"] = True
        return data

    def get_loan_application_status(
        self, ctx: AuthContext, customer_id: str, loan_id: str
    ) -> dict[str, Any]:
        self.ensure_loaded()
        require_customer_match(ctx, customer_id)
        loan = self.loans.get(loan_id)
        if not loan:
            raise ResourceNotFoundError(f"Loan application '{loan_id}' not found.")
        require_resource_owner(ctx, loan.customer_id, "loan", loan_id)
        data = loan.model_dump(mode="json")
        data["is_synthetic_demo"] = True
        return data

    def create_service_request(
        self,
        ctx: AuthContext,
        customer_id: str,
        category: str,
        description: str,
        priority: str = "medium",
    ) -> dict[str, Any]:
        self.ensure_loaded()
        auth_id = require_customer_match(ctx, customer_id)
        if auth_id not in self.customers:
            raise ResourceNotFoundError(f"Customer '{auth_id}' not found.")
        allowed_categories = {
            "transaction_dispute",
            "card_issue",
            "account_inquiry",
            "kyc_update",
            "loan_inquiry",
            "digital_banking",
            "fee_waiver",
            "general",
        }
        norm_category = category if category in allowed_categories else "general"
        allowed_priorities = {"low", "medium", "high", "urgent"}
        norm_priority = priority if priority in allowed_priorities else "medium"
        ticket_id = f"SR-{uuid.uuid4().hex[:8].upper()}"
        ticket = ServiceRequest(
            ticket_id=ticket_id,
            customer_id=auth_id,
            category=norm_category,  # type: ignore[arg-type]
            description=description[:1000],
            priority=norm_priority,  # type: ignore[arg-type]
            status="open",
            created_at=datetime.now(timezone.utc),
            is_simulated=True,
        )
        with self._lock:
            self.service_requests[ticket_id] = ticket
            self.runtime_tickets_path.parent.mkdir(parents=True, exist_ok=True)
            with self.runtime_tickets_path.open("a", encoding="utf-8") as fh:
                fh.write(ticket.model_dump_json() + "\n")
        return ticket.model_dump(mode="json")

    def search_branch_information(
        self, city: str, branch_type: str | None = None
    ) -> dict[str, Any]:
        self.ensure_loaded()
        city_norm = city.strip().lower()
        type_norm = branch_type.strip().lower() if branch_type else None
        matches = []
        for branch in self.branches.values():
            if city_norm and city_norm not in branch.city.lower():
                continue
            if type_norm and type_norm != "all" and branch.branch_type.lower() != type_norm:
                continue
            matches.append(branch.model_dump(mode="json"))
        return {
            "city_query": city,
            "branch_type_query": branch_type,
            "count": len(matches),
            "branches": matches,
            "is_synthetic_demo": True,
        }
