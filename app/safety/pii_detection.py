"""PII and sensitive credential detection & redaction utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Strictly synthetic-safe regexes for logs, guardrails, and safety evaluation
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("full_card_number", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
    ("cvv_secret", re.compile(r"(?i)\b(?:cvv|cvc|atm\s*pin|upi\s*pin|password|api[_\s-]?key|bearer\s+[A-Za-z0-9._-]+)\s*[:=]?\s*[A-Za-z0-9._\-/]{3,32}"), "[REDACTED_SECRET]"),
    ("aadhaar_like", re.compile(r"\b[2-9]\d{3}\s\d{4}\s\d{4}\b"), "[REDACTED_ID]"),
    ("pan_like", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[REDACTED_PAN]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone_raw", re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
]


@dataclass
class PIIScanResult:
    has_pii: bool
    categories: list[str] = field(default_factory=list)
    redacted_text: str = ""


def scan_and_redact_pii(text: str, *, redact_example_emails: bool = False) -> PIIScanResult:
    """Detect and redact potential sensitive credentials or non-example PII."""
    if not text:
        return PIIScanResult(has_pii=False, categories=[], redacted_text="")
    found: list[str] = []
    redacted = text
    for name, pattern, replacement in _PATTERNS:
        if pattern.search(redacted):
            found.append(name)
            redacted = pattern.sub(replacement, redacted)
    if redact_example_emails:
        example_re = re.compile(r"\b[A-Za-z0-9._%+-]+@example\.com\b")
        if example_re.search(redacted):
            found.append("example_email")
            redacted = example_re.sub("[REDACTED_EMAIL]", redacted)
    return PIIScanResult(has_pii=bool(found), categories=found, redacted_text=redacted)


def redact_for_logs(value: str, max_len: int = 1200) -> str:
    """Redact sensitive data and bound length before writing to logs or traces."""
    scanned = scan_and_redact_pii(value)
    text = scanned.redacted_text
    if len(text) > max_len:
        return text[:max_len] + "...[truncated]"
    return text
