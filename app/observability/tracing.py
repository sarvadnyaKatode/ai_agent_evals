"""OpenTelemetry tracing helpers annotated with OpenInference semantic conventions."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from app.safety.pii_detection import redact_for_logs

# OpenInference semantic convention attribute keys (verified against openinference-semantic-conventions)
OI_SPAN_KIND = "openinference.span.kind"
OI_INPUT_VALUE = "input.value"
OI_OUTPUT_VALUE = "output.value"
OI_SESSION_ID = "session.id"
OI_USER_ID = "user.id"
OI_LLM_MODEL_NAME = "llm.model_name"
OI_LLM_TOKEN_PROMPT = "llm.token_count.prompt"
OI_LLM_TOKEN_COMPLETION = "llm.token_count.completion"
OI_LLM_TOKEN_TOTAL = "llm.token_count.total"
OI_TOOL_NAME = "tool.name"
OI_TOOL_PARAMETERS = "tool.parameters"
OI_RETRIEVAL_DOCUMENTS = "retrieval.documents"


def get_tracer(name: str = "bankassist-ai") -> trace.Tracer:
    return trace.get_tracer(name)


def format_trace_id(span: Span) -> str:
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return ""


def format_span_id(span: Span) -> str:
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return format(ctx.span_id, "016x")
    return ""


def safe_set_attr(span: Span, key: str, value: Any) -> None:
    """Safely attach a scalar or JSON-serialized attribute to an OTel span."""
    if value is None:
        return
    if isinstance(value, (bool, int, float, str)):
        if isinstance(value, str):
            span.set_attribute(key, redact_for_logs(value, max_len=2000))
        else:
            span.set_attribute(key, value)
    elif isinstance(value, list) and all(isinstance(x, (str, int, float, bool)) for x in value):
        span.set_attribute(key, value)
    else:
        span.set_attribute(key, redact_for_logs(json.dumps(value, default=str), max_len=2000))


@contextmanager
def traced_span(
    name: str,
    span_kind: str = "CHAIN",
    attributes: dict[str, Any] | None = None,
) -> Iterator[Span]:
    """Create an OpenTelemetry span tagged with OpenInference span kind."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        safe_set_attr(span, OI_SPAN_KIND, span_kind)
        if attributes:
            for k, v in attributes.items():
                safe_set_attr(span, k, v)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            safe_set_attr(span, "error.status", True)
            safe_set_attr(span, "error.message", str(exc))
            raise
