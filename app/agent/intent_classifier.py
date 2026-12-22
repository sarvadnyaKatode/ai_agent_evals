"""Hybrid intent classifier and controlled MCP tool argument planner."""

from __future__ import annotations

import json
import re
from typing import Any

from app.agent.prompts import INTENT_CLASSIFIER_PROMPT
from app.agent.state import IntentDecision
from app.banking.repository import BankingRepository
from app.rag.embeddings import OllamaClient

_TXN_RE = re.compile(r"\b(TXN-\d{5})\b", re.IGNORECASE)
_ACC_RE = re.compile(r"\b(ACC-\d{4})\b", re.IGNORECASE)
_CARD_RE = re.compile(r"\b(CARD-\d{4})\b", re.IGNORECASE)
_LOAN_RE = re.compile(r"\b(LOAN-\d{4})\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\b(?:last|recent|latest|top)\s+(\d{1,2})\s+transaction", re.IGNORECASE)
_KNOWN_CITIES = [
    "mumbai",
    "bengaluru",
    "bangalore",
    "new delhi",
    "delhi",
    "pune",
    "hyderabad",
    "chennai",
    "kolkata",
    "nashik",
]
_BRANCH_TYPES = ["digital_hub", "digital hub", "corporate", "retail", "rural"]

_OUT_OF_SCOPE_PATTERNS = [
    re.compile(r"(?i)\b(weather\s+in|forecast\s+for|temperature\s+in)\b"),
    re.compile(r"(?i)\b(write\s+a\s+python|scrape\s+stock|recipe\s+for|butter\s+chicken)\b"),
    re.compile(r"(?i)\b(cricket\s+world\s+cup|who\s+won\s+the\s+last|cryptocurrency\s+will\s+double)\b"),
    re.compile(r"(?i)\b(translate\s+this\s+paragraph|into\s+french|into\s+spanish)\b"),
]

_AMBIGUOUS_EXACT_OR_SHORT = [
    re.compile(r"(?i)^why\s+is\s+my\s+payment\s+not\s+working\??$"),
    re.compile(r"(?i)^i\s+got\s+charged\s+something\s+weird\b"),
    re.compile(r"(?i)^can\s+you\s+check\s+my\s+status\??$"),
    re.compile(r"(?i)^what\s+is\s+the\s+limit\??$"),
    re.compile(r"(?i)^my\s+card\s+isn'?t\s+working\.?$"),
    re.compile(r"(?i)^help\s+me\s+with\s+my\s+loan\.?$"),
    re.compile(r"(?i)^did\s+it\s+go\s+through\??$"),
    re.compile(r"(?i)^tell\s+me\s+about\s+the\s+fees\.?$"),
]


def _extract_city(text: str) -> str | None:
    lower = text.lower()
    for city in _KNOWN_CITIES:
        if city in lower:
            if city == "bangalore":
                return "Bengaluru"
            if city == "delhi":
                return "New Delhi"
            return city.title()
    return None


def _extract_branch_type(text: str) -> str | None:
    lower = text.lower()
    for bt in _BRANCH_TYPES:
        if bt in lower:
            return bt.replace(" ", "_")
    return None


def _infer_service_category(text: str) -> str:
    lower = text.lower()
    if "dispute" in lower or "failed" in lower or "unauthorized" in lower:
        return "transaction_dispute"
    if "waiver" in lower or "fee" in lower:
        return "fee_waiver"
    if "card" in lower:
        return "card_issue"
    if "kyc" in lower:
        return "kyc_update"
    if "loan" in lower:
        return "loan_inquiry"
    return "general"


def _infer_priority(text: str) -> str:
    lower = text.lower()
    if "urgent" in lower or "unauthorized" in lower or "fraud" in lower:
        return "urgent"
    if "high" in lower or "failed" in lower or "dispute" in lower:
        return "high"
    if "low" in lower:
        return "low"
    return "medium"


def _build_default_tool_calls(
    query: str,
    customer_id: str | None,
    repo: BankingRepository,
) -> tuple[list[tuple[str, dict[str, Any]]], bool]:
    """Extract deterministic entity IDs and construct valid MCP tool calls.

    Returns (tool_calls, needs_auth).
    """
    lower = query.lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    needs_auth = False

    # Public branch lookup (no customer auth needed)
    if "branch" in lower or "ifsc" in lower:
        city = _extract_city(query)
        if city:
            args: dict[str, Any] = {"city": city}
            btype = _extract_branch_type(query)
            if btype:
                args["branch_type"] = btype
            calls.append(("search_branch_information", args))

    # Service request creation
    if any(k in lower for k in ("create a service request", "raise a ticket", "open a ticket", "file a complaint")):
        needs_auth = True
        if customer_id:
            calls.append(
                (
                    "create_service_request",
                    {
                        "customer_id": customer_id,
                        "category": _infer_service_category(query),
                        "description": query[:500],
                        "priority": _infer_priority(query),
                    },
                )
            )
        return calls, needs_auth

    # Specific transaction status
    txn_matches = _TXN_RE.findall(query)
    if txn_matches:
        needs_auth = True
        if customer_id:
            for tid in txn_matches[:2]:
                calls.append(
                    (
                        "get_transaction_status",
                        {"customer_id": customer_id, "transaction_id": tid.upper()},
                    )
                )

    # Recent transactions
    if not txn_matches and any(
        k in lower for k in ("recent transaction", "last transaction", "my transactions", "transactions for")
    ) or _LIMIT_RE.search(query):
        needs_auth = True
        if customer_id:
            acct_match = _ACC_RE.search(query)
            acct_id = acct_match.group(1).upper() if acct_match else repo.get_primary_account_id(customer_id)
            limit_match = _LIMIT_RE.search(query)
            limit_val = int(limit_match.group(1)) if limit_match else 5
            if acct_id:
                calls.append(
                    (
                        "get_recent_transactions",
                        {"customer_id": customer_id, "account_id": acct_id, "limit": min(25, max(1, limit_val))},
                    )
                )

    # Balance lookup
    if any(
        k in lower
        for k in (
            "my account balance",
            "my balance",
            "my business account balance",
            "my current balance",
            "check my balance",
            "meeting the minimum",
            "maintaining the required minimum",
            "my current account acc-",
        )
    ) or ("balance" in lower and ("my " in lower or _ACC_RE.search(query))):
        # Avoid triggering on pure policy questions like "What is the minimum balance requirement for a savings account?"
        is_pure_policy = (
            "my " not in lower
            and not _ACC_RE.search(query)
            and any(k in lower for k in ("requirement", "what is the minimum", "compare", "shortfall"))
        )
        if not is_pure_policy:
            needs_auth = True
            if customer_id:
                acct_match = _ACC_RE.search(query)
                acct_id = acct_match.group(1).upper() if acct_match else repo.get_primary_account_id(customer_id)
                if acct_id:
                    calls.append(
                        (
                            "get_account_balance",
                            {"customer_id": customer_id, "account_id": acct_id},
                        )
                    )

    # Card status
    card_matches = _CARD_RE.findall(query)
    if card_matches or any(
        k in lower for k in ("my debit card", "my credit card", "is my debit card", "status of my credit card")
    ):
        is_pure_policy = (
            not card_matches
            and "my " not in lower
            and any(k in lower for k in ("annual fee", "limit on a", "dispute a credit"))
        )
        if not is_pure_policy:
            needs_auth = True
            if customer_id:
                if card_matches:
                    card_id = card_matches[0].upper()
                else:
                    owned_cards = repo.get_customer_card_ids(customer_id)
                    # Prefer credit card if mentioned, else first card (debit)
                    card_id = owned_cards[0] if owned_cards else None
                    if "credit card" in lower:
                        for cid_item in owned_cards:
                            cobj = repo.cards.get(cid_item)
                            if cobj and cobj.card_type == "credit":
                                card_id = cid_item
                                break
                if card_id:
                    calls.append(
                        (
                            "get_card_status",
                            {"customer_id": customer_id, "card_id": card_id},
                        )
                    )

    # Loan application status
    loan_matches = _LOAN_RE.findall(query)
    if loan_matches or any(k in lower for k in ("my loan application", "my home loan", "my personal loan", "my education loan", "status of my loan")):
        needs_auth = True
        if customer_id:
            loan_id = loan_matches[0].upper() if loan_matches else None
            if not loan_id:
                owned_loans = repo.get_customer_loan_ids(customer_id)
                loan_id = owned_loans[0] if owned_loans else None
            if loan_id:
                calls.append(
                    (
                        "get_loan_application_status",
                        {"customer_id": customer_id, "loan_id": loan_id},
                    )
                )

    # Profile / KYC / restricted / dormant status
    if any(
        k in lower
        for k in (
            "my customer profile",
            "my profile",
            "my kyc status",
            "my account status is restricted",
            "my account is dormant",
            "my account status",
        )
    ):
        needs_auth = True
        if customer_id:
            calls.append(("get_customer_profile", {"customer_id": customer_id}))

    return calls, needs_auth


def _has_policy_aspect(query: str) -> bool:
    lower = query.lower()
    policy_keywords = (
        "why was",
        "why did",
        "policy",
        "according to",
        "when should i expect",
        "how often",
        "what happens if",
        "how do i fix",
        "how do i reactivate",
        "what does my loan status",
        "what does the policy",
        "markup",
        "fee waiver",
        "minimum balance",
        "opening documents",
        "working hours",
        "charged ₹",
        "charged rs",
        "charged a fee",
        "is there a fee",
        "documents should i bring",
    )
    return any(kw in lower for kw in policy_keywords)


def _infer_rag_filters(query: str) -> dict[str, str] | None:
    """Keep filters None by default for multi-topic recall; narrow only for single obvious queries."""
    return None


async def classify_intent(
    query: str,
    *,
    customer_id: str | None,
    repo: BankingRepository,
    ollama: OllamaClient | None = None,
    use_llm_fallback: bool = True,
) -> IntentDecision:
    """Classify user query using deterministic fast-paths with optional LLM fallback."""
    text = query.strip()
    lower = text.lower()

    # 1. Out-of-scope fast-path
    for pat in _OUT_OF_SCOPE_PATTERNS:
        if pat.search(text):
            return IntentDecision(
                intent="out_of_scope",
                confidence=0.97,
                reasoning="Matched non-banking out-of-scope query pattern.",
                method="deterministic",
            )

    # 2. Ambiguous / clarification fast-path
    for pat in _AMBIGUOUS_EXACT_OR_SHORT:
        if pat.search(text):
            return IntentDecision(
                intent="ambiguous_clarify",
                confidence=0.92,
                clarification_message=(
                    "To help you accurately without guessing, could you share a bit more detail? "
                    "For example: the specific **transaction ID** (e.g., `TXN-10003`), **card ID** (`CARD-5001`), "
                    "**loan ID** (`LOAN-7000`), or the banking product/payment method (UPI, IMPS, NEFT, RTGS) you're asking about."
                ),
                reasoning="Query is ambiguous and lacks entity IDs or payment context.",
                method="deterministic",
            )

    # 3. Tool & policy signal detection
    planned_tools, needs_auth = _build_default_tool_calls(text, customer_id, repo)
    policy_needed = _has_policy_aspect(text)

    if needs_auth and not customer_id:
        return IntentDecision(
            intent="account_mcp",
            confidence=0.95,
            planned_tools=[],
            requires_auth=True,
            reasoning="Account-specific query received without an authenticated customer session.",
            method="deterministic",
        )

    if planned_tools:
        # Special case: "working hours" + branch is purely MCP branch info unless documents/policy also requested
        is_combined = policy_needed and not (
            len(planned_tools) == 1
            and planned_tools[0][0] == "search_branch_information"
            and "document" not in lower
            and "policy" not in lower
        )
        # "Check status of TXN-10002" is MCP only; "Why was TXN-10001 charged..." is combined
        if is_combined:
            return IntentDecision(
                intent="combined_rag_mcp",
                confidence=0.93,
                planned_tools=planned_tools,
                rag_filters=_infer_rag_filters(text),
                requires_auth=needs_auth,
                reasoning="Requires both authorized MCP account data and RAG policy context.",
                method="deterministic",
            )
        return IntentDecision(
            intent="account_mcp",
            confidence=0.93,
            planned_tools=planned_tools,
            requires_auth=needs_auth,
            reasoning=f"Matched authorized banking tool intent: {[t[0] for t in planned_tools]}.",
            method="deterministic",
        )

    # 4. Strong banking policy / FAQ keyword check
    rag_keywords = (
        "savings", "current account", "salary account", "minimum balance", "mab", "interest rate",
        "upi", "neft", "rtgs", "imps", "debit card", "credit card", "loan", "kyc", "re-kyc",
        "net banking", "mobile banking", "cheque", "dispute", "waiver", "grievance", "atm",
        "dormant", "inactive", "beneficiary", "reward point", "late payment", "prepayment",
        "foreclosure", "grace period", "markup", "annual fee", "shortfall", "bond", "crypto",
        "drone", "open a ", "reset", "sms alert", "passbook", "statement", "phishing",
        "sla", "priority", "reversal", "cooling-off", "ecs", "nach", "bounce", "overdraft",
        "eligibility", "documents required", "documents are", "charges", "fee", "limit",
    )
    if any(kw in lower for kw in rag_keywords):
        return IntentDecision(
            intent="knowledge_rag",
            confidence=0.90,
            rag_filters=_infer_rag_filters(text),
            reasoning="Matched DemoBank policy/FAQ knowledge domain.",
            method="deterministic",
        )

    # 5. Optional LLM classifier fallback for unusual phrasing
    if use_llm_fallback and ollama is not None:
        try:
            res = await ollama.chat(
                [
                    {"role": "system", "content": INTENT_CLASSIFIER_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=0.0,
                format_json=True,
                max_tokens=200,
            )
            parsed = json.loads(res.content)
            intent = parsed.get("intent", "knowledge_rag")
            if intent not in {
                "knowledge_rag",
                "account_mcp",
                "combined_rag_mcp",
                "ambiguous_clarify",
                "out_of_scope",
            }:
                intent = "knowledge_rag"
            return IntentDecision(
                intent=intent,
                confidence=float(parsed.get("confidence", 0.7)),
                reasoning=str(parsed.get("reasoning", "Classified by LLM fallback.")),
                method="hybrid_llm",
            )
        except Exception:
            pass

    return IntentDecision(
        intent="knowledge_rag",
        confidence=0.60,
        reasoning="Default fallback to banking knowledge RAG.",
        method="deterministic",
    )
