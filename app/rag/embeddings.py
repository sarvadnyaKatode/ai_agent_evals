"""Async Ollama client for text generation and embeddings with validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    """Raised when Ollama is unavailable, missing a model, or fails a request."""


@dataclass
class OllamaChatResult:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


@dataclass
class OllamaValidationResult:
    reachable: bool
    available_models: list[str]
    chat_model_ready: bool
    embed_model_ready: bool
    embedding_dimension: int | None
    errors: list[str]


def _model_matches(requested: str, available: list[str]) -> bool:
    req = requested.strip().lower()
    for m in available:
        ml = m.strip().lower()
        if ml == req:
            return True
        if ":" not in req and ml == f"{req}:latest":
            return True
        if ml.split(":", 1)[0] == req.split(":", 1)[0] and (
            req.endswith(":latest") or ml.endswith(":latest")
        ):
            return True
    return False


class OllamaClient:
    """Thin async HTTP client wrapping Ollama REST APIs."""

    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embed_model: str,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.timeout_seconds = timeout_seconds

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                return [m["name"] for m in payload.get("models", []) if "name" in m]
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. "
                f"Ensure Ollama is installed and running (`ollama serve`). Details: {exc}"
            ) from exc

    async def validate_startup(self) -> OllamaValidationResult:
        """Check Ollama reachability, model availability, and embedding dimension."""
        errors: list[str] = []
        try:
            available = await self.list_models()
        except OllamaError as exc:
            return OllamaValidationResult(
                reachable=False,
                available_models=[],
                chat_model_ready=False,
                embed_model_ready=False,
                embedding_dimension=None,
                errors=[str(exc)],
            )

        chat_ok = _model_matches(self.chat_model, available)
        embed_ok = _model_matches(self.embed_model, available)

        if not chat_ok:
            errors.append(
                f"Configured chat model '{self.chat_model}' is not available in Ollama. "
                f"Run `ollama pull {self.chat_model}` or set OLLAMA_CHAT_MODEL to one of: {available}"
            )
        if not embed_ok:
            errors.append(
                f"Configured embedding model '{self.embed_model}' is not available in Ollama. "
                f"Run `ollama pull {self.embed_model}` or set OLLAMA_EMBED_MODEL to one of: {available}"
            )

        embed_dim: int | None = None
        if embed_ok:
            try:
                vec = await self.embed_text("dimension probe")
                embed_dim = len(vec)
                if embed_dim == 0:
                    errors.append(
                        f"Embedding model '{self.embed_model}' returned an empty vector."
                    )
                    embed_ok = False
            except OllamaError as exc:
                errors.append(str(exc))
                embed_ok = False

        return OllamaValidationResult(
            reachable=True,
            available_models=available,
            chat_model_ready=chat_ok,
            embed_model_ready=embed_ok,
            embedding_dimension=embed_dim,
            errors=errors,
        )

    async def embed_text(self, text: str, model: str | None = None) -> list[float]:
        """Generate an embedding vector for a single text string."""
        vecs = await self.embed_batch([text], model=model)
        return vecs[0]

    async def embed_batch(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Generate embedding vectors for a batch of strings using `/api/embed`."""
        if not texts:
            return []
        target_model = model or self.embed_model
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": target_model, "input": texts},
                )
                if resp.status_code == 404:
                    # Fallback to legacy single-prompt endpoint
                    results: list[list[float]] = []
                    for text in texts:
                        legacy = await client.post(
                            f"{self.base_url}/api/embeddings",
                            json={"model": target_model, "prompt": text},
                        )
                        legacy.raise_for_status()
                        results.append(legacy.json()["embedding"])
                    return results
                if resp.status_code >= 400:
                    raise OllamaError(
                        f"Ollama embedding request failed ({resp.status_code}) for model "
                        f"'{target_model}'. Run `ollama pull {target_model}`. Body: {resp.text[:300]}"
                    )
                payload = resp.json()
                embeddings = payload.get("embeddings")
                if not embeddings or len(embeddings) != len(texts):
                    raise OllamaError(
                        f"Unexpected embedding response shape from Ollama model '{target_model}'."
                    )
                return embeddings
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Failed to generate embeddings with Ollama model '{target_model}' "
                f"at {self.base_url}: {exc}"
            ) from exc

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.1,
        format_json: bool = False,
        max_tokens: int | None = None,
    ) -> OllamaChatResult:
        """Send a chat completion request to Ollama `/api/chat`."""
        import time

        target_model = model or self.chat_model
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if format_json:
            body["format"] = "json"

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=body)
                if resp.status_code >= 400:
                    raise OllamaError(
                        f"Ollama chat failed ({resp.status_code}) for model '{target_model}'. "
                        f"Run `ollama pull {target_model}`. Body: {resp.text[:300]}"
                    )
                payload = resp.json()
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Failed to invoke Ollama chat model '{target_model}' "
                f"at {self.base_url}: {exc}"
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        content = payload.get("message", {}).get("content", "")
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)
        return OllamaChatResult(
            content=content,
            model=payload.get("model", target_model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(elapsed_ms, 2),
            raw=payload,
        )
