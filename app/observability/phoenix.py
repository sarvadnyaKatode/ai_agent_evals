"""Arize Phoenix OpenTelemetry registration and evaluation annotation client."""

from __future__ import annotations

import logging
import threading
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_initialized = False
_tracer_provider: Any = None
_phoenix_available = False


def check_phoenix_health(collector_endpoint: str, timeout: float = 3.0) -> bool:
    """Return True if the Phoenix server responds cleanly."""
    url = f"{collector_endpoint.rstrip('/')}/healthz"
    try:
        resp = httpx.get(url, timeout=timeout)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def init_phoenix_tracing(
    *,
    enabled: bool = True,
    project_name: str = "bankassist-ai",
    collector_endpoint: str = "http://localhost:6006",
    otlp_endpoint: str | None = None,
) -> bool:
    """Register Arize Phoenix OpenTelemetry TracerProvider idempotently.

    Uses official `phoenix.otel.register` over HTTP/protobuf to avoid gRPC port
    conflicts and work cleanly with any running Phoenix instance.
    """
    global _initialized, _tracer_provider, _phoenix_available
    with _init_lock:
        if _initialized:
            return _phoenix_available
        _initialized = True
        if not enabled:
            logger.info("Arize Phoenix tracing disabled via configuration.")
            return False

        reachable = check_phoenix_health(collector_endpoint)
        if not reachable:
            logger.warning(
                "Arize Phoenix not reachable at %s; tracing will use local no-op provider.",
                collector_endpoint,
            )
            return False

        endpoint = otlp_endpoint or f"{collector_endpoint.rstrip('/')}/v1/traces"
        try:
            from phoenix.otel import register

            _tracer_provider = register(
                project_name=project_name,
                endpoint=endpoint,
                protocol="http/protobuf",
                batch=False,
                set_global_tracer_provider=True,
                verbose=False,
                auto_instrument=False,
            )
            _phoenix_available = True
            logger.info(
                "Arize Phoenix tracing registered (project=%s, endpoint=%s)",
                project_name,
                endpoint,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to register Arize Phoenix tracing: %s", exc)
            _phoenix_available = False
            return False


def is_phoenix_active() -> bool:
    return _phoenix_available


def log_span_annotations_to_phoenix(
    collector_endpoint: str,
    annotations: list[dict[str, Any]],
    *,
    sync: bool = False,
) -> tuple[bool, str | None]:
    """Attach evaluation annotations directly to Phoenix spans using `phoenix.client.Client`.

    Each item in `annotations` should contain:
    - span_id (16-hex-char OpenTelemetry span ID)
    - name (metric / evaluator name)
    - annotator_kind ("CODE" | "LLM" | "HUMAN")
    - score (float)
    - label (str)
    - explanation (str)
    - metadata (dict)
    """
    if not annotations:
        return True, None
    try:
        from phoenix.client import Client

        client = Client(base_url=collector_endpoint.rstrip("/"))
        payload = [
            {
                "span_id": item["span_id"],
                "name": item["name"],
                "annotator_kind": item.get("annotator_kind", "CODE"),
                "result": {
                    "score": float(item["score"]),
                    "label": str(item.get("label", "pass" if item["score"] >= 0.8 else "fail")),
                    "explanation": str(item.get("explanation", ""))[:1000],
                },
                "metadata": item.get("metadata", {}),
            }
            for item in annotations
            if item.get("span_id")
        ]
        if not payload:
            return False, "No valid span_ids present in annotation batch."
        client.spans.log_span_annotations(span_annotations=payload, sync=sync)
        return True, None
    except Exception as exc:
        logger.warning("Failed to log annotations to Phoenix: %s", exc)
        return False, str(exc)
