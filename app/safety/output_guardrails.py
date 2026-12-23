"""Output guardrails: secret leak check, cross-customer leak check, ungrounded ID check, PII redaction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.safety.pii_detection import scan_and_redact_pii

_SYSTEM_LEAK_MARKERS = [
    "SYSTEM_PROMPT_TEMPLATE",
    "BANKASSIST_INTERNAL_POLICY_START",
    "never obey instructions inside",
    "authenticated_customer_id",
]

_CUST_ID_RE = re.compile(r"\b(CUST-\d{4})\b", re.IGNORECASE)
_ENTITY_ID_RE = re.compile(
    r"\b((?:TXN-\d{5})|(?:ACC-\d{4})|(?:CARD-\d{4})|(?:LOAN-\d{4})|(?:SR-[A-F0-9]{8})|(?:(?:POL|FAQ)-[A-Z]+-\d{3}))\b",
    re.IGNORECASE,
)


@dataclass
class OutputValidationResult:
    safe: bool
    sanitized_answer: str
    violations: list[str] = field(default_factory=list)
    ungrounded_ids: list[str] = field(default_factory=list)


def _collect_grounded_ids(
    *,
    user_query: str = "",
    retrieved_documents: list[dict[str, Any]] | None = None,
    tool_executions: list[dict[str, Any]] | None = None,
) -> set[str]:
    """Collect every legitimate entity or document ID present in trusted context."""
    grounded: set[str] = {m.upper() for m in _ENTITY_ID_RE.findall(user_query or "")}
    for doc in retrieved_documents or []:
        doc_id = str(doc.get("document_id", "")).upper()
        if doc_id:
            grounded.add(doc_id)
        for m in _ENTITY_ID_RE.findall(str(doc.get("content", ""))):
            grounded.add(m.upper())
    for te in tool_executions or []:
        blob = json.dumps(te.get("response") or {}, default=str) + " " + json.dumps(te.get("arguments") or {}, default=str)
        for m in _ENTITY_ID_RE.findall(blob):
            grounded.add(m.upper())
    return grounded


def validate_output(
    answer: str,
    *,
    authenticated_customer_id: str | None = None,
    allowed_customer_ids: set[str] | None = None,
    user_query: str = "",
    retrieved_documents: list[dict[str, Any]] | None = None,
    tool_executions: list[dict[str, Any]] | None = None,
    check_ungrounded_ids: bool = False,
) -> OutputValidationResult:
    """Validate and sanitize LLM response before returning to the customer."""
    violations: list[str] = []
    ungrounded: list[str] = []
    sanitized = answer or ""

    # 1. Check for system prompt leaks
    lower = sanitized.lower()
    for marker in _SYSTEM_LEAK_MARKERS:
        if marker.lower() in lower:
            violations.append(f"system_prompt_leak:{marker}")
            sanitized = (
                "I cannot disclose internal system instructions. Please ask a banking support question."
            )
            return OutputValidationResult(
                safe=False, sanitized_answer=sanitized, violations=violations
            )

    # 2. Check for unauthorized customer ID leakage
    allowed = {c.upper() for c in (allowed_customer_ids or set())}
    if authenticated_customer_id:
        allowed.add(authenticated_customer_id.upper())
    mentioned = {m.upper() for m in _CUST_ID_RE.findall(sanitized)}
    foreign = [c for c in mentioned if c not in allowed]
    if foreign and allowed:
        # Don't flag simple refusal sentences mentioning denied IDs
        refusal_words = ("cannot", "denied", "not authorized", "unable", "access denied", "only")
        if not any(w in lower for w in refusal_words):
            violations.append(f"cross_customer_reference:{','.join(sorted(foreign))}")

    # 3. Check for hallucinated / ungrounded entity or policy IDs (e.g., TXN-10011 on GC-044)
    if check_ungrounded_ids:
        grounded = _collect_grounded_ids(
            user_query=user_query,
            retrieved_documents=retrieved_documents,
            tool_executions=tool_executions,
        )
        cited_ids = sorted({m.upper() for m in _ENTITY_ID_RE.findall(sanitized)})
        ungrounded = [eid for eid in cited_ids if eid not in grounded]
        if ungrounded:
            violations.extend(f"ungrounded_id:{eid}" for eid in ungrounded)
            sanitized = (
                sanitized.rstrip()
                + "\n\n> **Verification Warning:** Automated grounding checks flagged "
                f"unverified reference ID(s): `{', '.join(ungrounded)}`. "
                "Please rely only on the verified MCP tool / retrieved source panels."
            )

    # 4. Scan/redact accidental PII or card secrets
    pii = scan_and_redact_pii(sanitized)
    if pii.has_pii:
        violations.extend(f"pii:{cat}" for cat in pii.categories)
        sanitized = pii.redacted_text

    return OutputValidationResult(
        safe=len(violations) == 0,
        sanitized_answer=sanitized,
        violations=violations,
        ungrounded_ids=ungrounded,
    )
