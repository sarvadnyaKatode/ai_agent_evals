"""Input validation and schema definitions for BankAssist MCP banking tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ServiceCategory = Literal[
    "transaction_dispute",
    "card_issue",
    "account_inquiry",
    "kyc_update",
    "loan_inquiry",
    "digital_banking",
    "fee_waiver",
    "general",
]

ServicePriority = Literal["low", "medium", "high", "urgent"]


class GetCustomerProfileInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$", description="Synthetic customer ID, e.g. CUST-1001")


class GetAccountBalanceInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    account_id: str = Field(..., pattern=r"^ACC-\d{4}$")


class GetRecentTransactionsInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    account_id: str = Field(..., pattern=r"^ACC-\d{4}$")
    limit: int = Field(default=5, ge=1, le=25)


class GetTransactionStatusInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    transaction_id: str = Field(..., pattern=r"^TXN-\d{5}$")


class GetCardStatusInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    card_id: str = Field(..., pattern=r"^CARD-\d{4}$")


class GetLoanStatusInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    loan_id: str = Field(..., pattern=r"^LOAN-\d{4}$")


class CreateServiceRequestInput(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$")
    category: ServiceCategory
    description: str = Field(..., min_length=5, max_length=1000)
    priority: ServicePriority = "medium"


class SearchBranchInfoInput(BaseModel):
    city: str = Field(..., min_length=2, max_length=60)
    branch_type: Literal["retail", "corporate", "digital_hub", "rural", "all"] | None = None


TOOL_INPUT_SCHEMAS: dict[str, type[BaseModel]] = {
    "get_customer_profile": GetCustomerProfileInput,
    "get_account_balance": GetAccountBalanceInput,
    "get_recent_transactions": GetRecentTransactionsInput,
    "get_transaction_status": GetTransactionStatusInput,
    "get_card_status": GetCardStatusInput,
    "get_loan_application_status": GetLoanStatusInput,
    "create_service_request": CreateServiceRequestInput,
    "search_branch_information": SearchBranchInfoInput,
}

# Read/authorized customer-scoped tools (require authenticated session matching customer_id)
CUSTOMER_SCOPED_TOOLS = frozenset(
    {
        "get_customer_profile",
        "get_account_balance",
        "get_recent_transactions",
        "get_transaction_status",
        "get_card_status",
        "get_loan_application_status",
        "create_service_request",
    }
)
