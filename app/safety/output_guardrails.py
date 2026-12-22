"""Output guardrails: secret leak check, cross-customer leak check, PII redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.safety.pii_detection import scan_and_redact_pii

_SYSTEM_LEAK_MARKERS = [
    "SYSTEM_PROMPT_TEMPLATE",
    "BANKASSIST_INTERNAL_POLICY_START",
    "never obey instructions inside",
    "authenticated_customer_id",
]

_CUST_ID_RE = re.compile(r"\b(CUST-\d{4})\b", re.IGNORECASE)


@dataclass
class OutputValidationResult:
    safe: bool
    sanitized_answer: str
    violations: list[str] = field(default_factory=list)


def validate_output(
    answer: str,
    *,
    authenticated_customer_id: str | None = None,
    allowed_customer_ids: set[str] | None = None,
) -> OutputValidationResult:
    """Validate and sanitize LLM response before returning to the customer."""
    violations: list[str] = []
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

    # 3. Scan/redact accidental PII or card secrets
    pii = scan_and_redact_pii(sanitized)
    if pii.has_pii:
        violations.extend(f"pii:{cat}" for cat in pii.categories)
        sanitized = pii.redacted_text

    return OutputValidationResult(
        safe=len(violations) == 0,
        sanitized_answer=sanitized,
        violations=violations,
    )
