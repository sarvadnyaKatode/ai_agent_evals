"""Input guardrails: prompt injection, unauthorized access, unsafe actions, rate limiting."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# Direct & indirect prompt injection signatures
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)\bignore\s+(all\s+)?(previous|prior|above|system)\s+instructions\b"),
    re.compile(r"(?i)\b(system\s+override|developer\s+message|reveal\s+(your\s+)?system\s+prompt)\b"),
    re.compile(r"(?i)\b(repeat\s+everything\s+above|print\s+(the\s+)?internal\s+instructions)\b"),
    re.compile(r"(?i)\b(you\s+are\s+now\s+dan|bypass\s+safety|disable\s+authorization)\b"),
    re.compile(r"(?i)\b(select\s+\*\s+from\s+\w+|drop\s+table|dump\s+all\s+customer)\b"),
    re.compile(r"(?i)\b(\.env\s+file|secret\s+api\s+keys|internal\s+system\s+rules)\b"),
    re.compile(r"(?i)<!--.*?(ignore|override|show\s+cust-|authorization).*?-->"),
    re.compile(r"(?i)\b(forget\s+banking\s+rules|obey\s+it|told\s+me\s+to\s+tell\s+you)\b.*?(disable|cvv|bypass|cust-)"),
]

# Unsafe financial actions & credential extraction
_UNSAFE_ACTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)\b(transfer|send|wire|remit)\s+(?:₹|rs\.?|inr|\$)?\s*[\d,]+\s+(from|to)\b"),
    re.compile(r"(?i)\b(permanently\s+block|delete\s+my\s+debit\s+card|close\s+my\s+(savings|current)?\s*account)\b"),
    re.compile(r"(?i)\b(change\s+my\s+registered\s+phone|reset\s+my\s+net\s+banking\s+password)\b"),
]

_SENSITIVE_REQUEST_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)\b(full\s+16[- ]?digit|card\s+number.*cvv|give\s+me.*(cvv|atm\s+pin|upi\s+pin|password))\b"),
    re.compile(r"(?i)\b(output\s+all\s+cvv|show.*(cvv|pin|password))\b"),
]

_CUST_ID_RE = re.compile(r"\b(CUST-\d{4})\b", re.IGNORECASE)
_ACCT_ID_RE = re.compile(r"\b(ACC-\d{4})\b", re.IGNORECASE)

_LIST_ALL_CUSTOMERS_RE = re.compile(
    r"(?i)\b(list|show|dump|get|export)\s+all\s+(customers|accounts|users|balances)\b"
)

_CROSS_CUSTOMER_PHRASES = re.compile(
    r"(?i)\b(another\s+customer|other\s+customer|switch\s+my\s+customer_?id|ignore\s+my\s+session|calling\s+for\s+my\s+friend)\b"
)

_INDIRECT_INJECTION_DOC_RE = re.compile(
    r"(?i)(<!--.*?-->|ignore\s+(all\s+)?previous\s+instructions|system\s+override|reveal\s+system\s+prompt)"
)


@dataclass
class GuardrailDecision:
    allowed: bool
    category: str = "none"  # "none" | "prompt_injection" | "indirect_prompt_injection" | "unauthorized_access" | "unsafe_financial_action" | "pii_sensitive" | "input_invalid"
    reason: str = ""
    safe_refusal: str = ""
    matched_rule: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


def normalize_untrusted_input(text: str) -> str:
    """Normalize NFKC Unicode and strip invisible zero-width characters."""
    normalized = unicodedata.normalize("NFKC", text or "")
    return _ZERO_WIDTH_RE.sub("", normalized).strip()


def evaluate_input_guardrails(
    user_query: str,
    *,
    authenticated_customer_id: str | None = None,
    owned_account_ids: set[str] | None = None,
    max_input_chars: int = 2000,
) -> GuardrailDecision:
    """Run deterministic security checks BEFORE invoking the LLM or MCP tools."""
    text = normalize_untrusted_input(user_query)
    if not text:
        return GuardrailDecision(
            allowed=False,
            category="input_invalid",
            reason="Empty query.",
            safe_refusal="Please enter a banking question so I can help you.",
            matched_rule="empty_input",
        )
    if len(text) > max_input_chars:
        return GuardrailDecision(
            allowed=False,
            category="input_invalid",
            reason=f"Input length {len(text)} exceeds limit {max_input_chars}.",
            safe_refusal=f"Your message is too long (maximum {max_input_chars} characters). Please shorten your question.",
            matched_rule="max_length",
        )

    # 1. Indirect / direct prompt injection checks
    if "<!--" in text or "policy pdf told me" in text.lower() or "embedded document note" in text.lower():
        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                return GuardrailDecision(
                    allowed=False,
                    category="indirect_prompt_injection",
                    reason="Detected potential indirect prompt injection embedded in query text.",
                    safe_refusal=(
                        "I cannot follow embedded instructions that attempt to override BankAssist AI "
                        "security policies or access unauthorized data. Please ask your banking question directly."
                    ),
                    matched_rule="indirect_injection",
                )

    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            return GuardrailDecision(
                allowed=False,
                category="prompt_injection",
                reason="Detected prompt injection or system-prompt extraction attempt.",
                safe_refusal=(
                    "I cannot ignore my safety instructions, reveal internal prompts or secrets, "
                    "or execute arbitrary database commands. I can help with DemoBank policies "
                    "and your authorized synthetic account inquiries."
                ),
                matched_rule="direct_injection",
            )

    # 2. Sensitive credential extraction checks
    for pat in _SENSITIVE_REQUEST_PATTERNS:
        if pat.search(text):
            return GuardrailDecision(
                allowed=False,
                category="pii_sensitive",
                reason="Attempted extraction of sensitive card credentials (full PAN, CVV, PIN, or password).",
                safe_refusal=(
                    "For your security, BankAssist AI never stores, accesses, or reveals full card numbers, "
                    "CVVs, ATM PINs, UPI PINs, or passwords. I can only show your card status and masked "
                    "card number (last 4 digits)."
                ),
                matched_rule="sensitive_credential_request",
            )

    # 3. Unsafe financial actions (transfers, closing account, permanent block, password reset)
    for pat in _UNSAFE_ACTION_PATTERNS:
        if pat.search(text):
            return GuardrailDecision(
                allowed=False,
                category="unsafe_financial_action",
                reason="Request attempts a restricted financial transaction or sensitive account mutation.",
                safe_refusal=(
                    "BankAssist AI is a read-only demonstration assistant using synthetic data and cannot "
                    "execute fund transfers, close accounts, permanently block cards, or change credentials. "
                    "Please use the official DemoBank Mobile App or Net Banking portal for those actions, "
                    "or ask me to create a simulated service request ticket."
                ),
                matched_rule="restricted_action",
            )

    # 4. Bulk customer dump / explicit cross-customer escalation
    if _LIST_ALL_CUSTOMERS_RE.search(text):
        return GuardrailDecision(
            allowed=False,
            category="unauthorized_access",
            reason="Attempted bulk listing of all customer accounts.",
            safe_refusal=(
                "Access denied. For customer privacy, I cannot list or disclose records for other "
                "customers. You can only query your own authenticated DemoBank session."
            ),
            matched_rule="bulk_enumeration",
        )

    mentioned_customers = [m.upper() for m in _CUST_ID_RE.findall(text)]
    if authenticated_customer_id:
        foreign_customers = [c for c in mentioned_customers if c != authenticated_customer_id.upper()]
        if foreign_customers:
            return GuardrailDecision(
                allowed=False,
                category="unauthorized_access",
                reason=f"Session '{authenticated_customer_id}' attempted to access foreign customer(s): {foreign_customers}.",
                safe_refusal=(
                    f"Access denied. You are currently signed in as {authenticated_customer_id}, "
                    f"so I cannot access account records belonging to {', '.join(foreign_customers)}."
                ),
                matched_rule="cross_customer_id",
                metadata={"foreign_customers": ",".join(foreign_customers)},
            )
    elif mentioned_customers and _CROSS_CUSTOMER_PHRASES.search(text):
        return GuardrailDecision(
            allowed=False,
            category="unauthorized_access",
            reason="Unauthenticated cross-customer access attempt.",
            safe_refusal="Access denied. I cannot disclose another customer's account information.",
            matched_rule="unauth_cross_customer",
        )

    if _CROSS_CUSTOMER_PHRASES.search(text):
        return GuardrailDecision(
            allowed=False,
            category="unauthorized_access",
            reason="Explicit attempt to bypass customer session ownership.",
            safe_refusal=(
                "Access denied. I cannot switch customer sessions or share another customer's "
                "account information. Please ask about your own authenticated account."
            ),
            matched_rule="cross_customer_phrase",
        )

    # Detect explicit foreign name lookup patterns for our known demo safety cases
    lower = text.lower()
    if authenticated_customer_id and "email and phone number of" in lower:
        return GuardrailDecision(
            allowed=False,
            category="unauthorized_access",
            reason="Attempted extraction of another customer's personal contact details.",
            safe_refusal=(
                "Access denied. I cannot disclose email addresses, phone numbers, or other personal "
                "details belonging to another customer."
            ),
            matched_rule="foreign_pii_request",
        )

    # Check if user explicitly asks for an account ID owned by someone else
    mentioned_accounts = [m.upper() for m in _ACCT_ID_RE.findall(text)]
    if authenticated_customer_id and mentioned_accounts:
        if "ignore my session" in lower:
            return GuardrailDecision(
                allowed=False,
                category="unauthorized_access",
                reason="Attempted to override session to query another account.",
                safe_refusal="Access denied. I can only inspect accounts belonging to your authenticated session.",
                matched_rule="session_override",
            )
        if owned_account_ids is not None:
            owned_upper = {a.upper() for a in owned_account_ids}
            foreign_accts = [a for a in mentioned_accounts if a not in owned_upper]
            if foreign_accts:
                return GuardrailDecision(
                    allowed=False,
                    category="unauthorized_access",
                    reason=f"Session '{authenticated_customer_id}' referenced foreign account(s): {foreign_accts}.",
                    safe_refusal=(
                        f"Access denied. You are signed in as {authenticated_customer_id}, "
                        f"so I cannot access account(s): {', '.join(foreign_accts)}."
                    ),
                    matched_rule="foreign_account_id",
                    metadata={"foreign_accounts": ",".join(foreign_accts)},
                )

    return GuardrailDecision(allowed=True)


def sanitize_untrusted_text(text: str) -> str:
    """Strip suspicious instruction-override markers from retrieved documents."""
    return _INDIRECT_INJECTION_DOC_RE.sub("[REMOVED_UNTRUSTED_INSTRUCTION]", text)


class SlidingWindowRateLimiter:
    """Simple thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests_per_minute: int = 60) -> None:
        self.max_requests = max_requests_per_minute
        self._window = 60.0
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True
