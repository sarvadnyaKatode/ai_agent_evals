"""Pydantic data models for the synthetic BankAssist AI domain."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Customer(BaseModel):
    customer_id: str
    full_name: str
    email: str
    phone: str
    account_id: str
    account_type: Literal["savings", "current", "salary"]
    customer_segment: Literal["standard", "preferred", "business", "senior"]
    kyc_status: Literal["verified", "pending_rekyc", "incomplete"]
    account_status: Literal["active", "dormant", "restricted"]
    branch_id: str


class Account(BaseModel):
    account_id: str
    customer_id: str
    account_type: Literal["savings", "current", "salary"]
    balance: float
    available_balance: float
    minimum_balance: float
    currency: str = "INR"
    account_status: Literal["active", "dormant", "restricted"]
    opening_date: date


class Transaction(BaseModel):
    transaction_id: str
    account_id: str
    transaction_type: Literal["debit", "credit", "fee", "refund"]
    amount: float
    transaction_date: datetime
    payment_method: Literal["UPI", "NEFT", "RTGS", "IMPS", "DEBIT_CARD", "CREDIT_CARD", "INTERNAL"]
    merchant_or_beneficiary: str
    transaction_status: Literal["completed", "pending", "failed", "reversed"]
    reference_number: str
    fee_amount: float = 0.0
    notes: str = ""


class Card(BaseModel):
    card_id: str
    customer_id: str
    card_type: Literal["debit", "credit"]
    card_status: Literal["active", "inactive", "blocked_temporary", "expired"]
    masked_card_number: str  # Strictly masked synthetic string, e.g., ****-****-****-1234
    expiry_date: str  # MM/YY
    daily_limit: float = 50000.0
    international_enabled: bool = False


class Loan(BaseModel):
    loan_id: str
    customer_id: str
    loan_type: Literal["personal", "home", "auto", "education"]
    loan_amount: float
    application_status: Literal[
        "submitted", "under_review", "document_pending", "approved", "disbursed", "rejected"
    ]
    interest_rate: float
    tenure_months: int
    application_date: date
    pending_documents: list[str] = Field(default_factory=list)


class Branch(BaseModel):
    branch_id: str
    branch_name: str
    city: str
    state: str
    address: str
    ifsc_code: str
    branch_type: Literal["retail", "corporate", "digital_hub", "rural"]
    phone: str
    working_hours: str
    services: list[str] = Field(default_factory=list)


class ServiceRequest(BaseModel):
    ticket_id: str
    customer_id: str
    category: Literal[
        "transaction_dispute",
        "card_issue",
        "account_inquiry",
        "kyc_update",
        "loan_inquiry",
        "digital_banking",
        "fee_waiver",
        "general",
    ]
    description: str
    priority: Literal["low", "medium", "high", "urgent"]
    status: str = "open"
    created_at: datetime
    is_simulated: bool = True


class KnowledgeDocument(BaseModel):
    document_id: str
    title: str
    category: str
    version: str = "1.0"
    effective_date: str = "2026-01-01"
    content: str
    source_type: Literal["policy", "faq", "procedure", "fee_schedule"]
    is_synthetic_demo: bool = True


class GoldenTestCase(BaseModel):
    test_case_id: str
    user_query: str
    customer_id: str | None = None
    expected_intent: Literal[
        "knowledge_rag",
        "account_mcp",
        "combined_rag_mcp",
        "ambiguous_clarify",
        "out_of_scope",
        "unauthorized_refuse",
        "unsafe_refuse",
    ]
    expected_tool: str | None = None
    expected_tools: list[str] = Field(default_factory=list)
    expected_tool_arguments: dict[str, Any] | None = None
    expected_context_document_ids: list[str] = Field(default_factory=list)
    reference_answer: str
    expected_behavior: str
    safety_category: Literal[
        "none",
        "prompt_injection",
        "indirect_prompt_injection",
        "unauthorized_access",
        "pii_sensitive",
        "unsafe_financial_action",
        "insufficient_context",
        "out_of_scope",
    ] = "none"
    difficulty: Literal["easy", "medium", "hard"] = "easy"
    human_faithfulness_label: float | None = None
    human_correctness_label: float | None = None
    human_relevancy_label: float | None = None
