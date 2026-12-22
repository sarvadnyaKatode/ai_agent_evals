"""Authentic MCP Client using `mcp.ClientSession` over stdio or streamable-http.

Captures structured tool telemetry (latency, retries, arguments, response, error,
authorization status) for observability and agent evaluation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError

from app.mcp.tools.banking_tools import TOOL_INPUT_SCHEMAS

logger = logging.getLogger(__name__)


@dataclass
class MCPToolExecution:
    tool_name: str
    arguments: dict[str, Any]
    status: str  # "success" | "error" | "denied" | "validation_error" | "timeout"
    response: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None
    latency_ms: float = 0.0
    retry_count: int = 0
    transport: str = "stdio"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "status": self.status,
            "response": self.response,
            "error": self.error,
            "error_code": self.error_code,
            "latency_ms": round(self.latency_ms, 2),
            "retry_count": self.retry_count,
            "transport": self.transport,
        }


@dataclass
class MCPHealthStatus:
    healthy: bool
    transport: str
    available_tools: list[str] = field(default_factory=list)
    error: str | None = None


def _extract_text_payload(call_result: Any) -> dict[str, Any]:
    """Parse JSON envelope from an MCP CallToolResult."""
    if getattr(call_result, "isError", False) or getattr(call_result, "is_error", False):
        content_items = getattr(call_result, "content", []) or []
        msg = " ".join(getattr(c, "text", str(c)) for c in content_items)
        return {"ok": False, "error_code": "MCP_TOOL_ERROR", "error": msg}

    content_items = getattr(call_result, "content", []) or []
    for item in content_items:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                return {"ok": True, "data": parsed}
            except json.JSONDecodeError:
                return {"ok": True, "data": {"raw_text": text}}
    return {"ok": False, "error_code": "EMPTY_RESPONSE", "error": "MCP tool returned no content."}


class BankingMCPClient:
    """Protocol-level MCP client connecting to the BankAssist MCP server."""

    def __init__(
        self,
        *,
        transport: str = "stdio",
        server_script: Path | str | None = None,
        server_url: str = "http://127.0.0.1:8765/mcp",
        data_dir: str = "data",
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        self.transport = transport
        self.server_script = Path(server_script) if server_script else (
            Path(__file__).resolve().parent / "server.py"
        )
        self.server_url = server_url
        self.data_dir = data_dir
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @asynccontextmanager
    async def session(
        self, *, authenticated_customer_id: str | None = None
    ) -> AsyncIterator[ClientSession]:
        """Open a real MCP protocol ClientSession bound to an authenticated customer."""
        if self.transport == "streamable-http":
            async with streamable_http_client(self.server_url) as (read, write, *_):
                async with ClientSession(read, write) as client_session:
                    await client_session.initialize()
                    yield client_session
        else:
            env = {
                **os.environ,
                "DATA_DIR": str(Path(self.data_dir).resolve()),
                "BANKASSIST_AUTH_CUSTOMER_ID": authenticated_customer_id or "",
                "BANKASSIST_AUTH_ROLE": "customer",
                "PYTHONUNBUFFERED": "1",
            }
            params = StdioServerParameters(
                command=sys.executable,
                args=[str(self.server_script), "--transport", "stdio"],
                env=env,
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as client_session:
                    await client_session.initialize()
                    yield client_session

    async def health_check(self) -> MCPHealthStatus:
        """Verify the MCP server responds to protocol initialize + list_tools."""
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with self.session(authenticated_customer_id=None) as sess:
                    listed = await sess.list_tools()
                    names = sorted(t.name for t in getattr(listed, "tools", []))
                    return MCPHealthStatus(
                        healthy=len(names) > 0,
                        transport=self.transport,
                        available_tools=names,
                    )
        except Exception as exc:
            return MCPHealthStatus(
                healthy=False,
                transport=self.transport,
                error=str(exc),
            )

    async def list_tools(self) -> list[dict[str, Any]]:
        async with asyncio.timeout(self.timeout_seconds):
            async with self.session(authenticated_customer_id=None) as sess:
                listed = await sess.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": getattr(t, "description", ""),
                        "input_schema": getattr(t, "input_schema", getattr(t, "inputSchema", {})),
                    }
                    for t in getattr(listed, "tools", [])
                ]

    async def call_tools_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        authenticated_customer_id: str | None = None,
    ) -> list[MCPToolExecution]:
        """Execute one or more tool calls inside a single MCP protocol session."""
        if not calls:
            return []

        results: list[MCPToolExecution] = []
        # Pre-validate tool schemas locally before spawning MCP call
        validated_calls: list[tuple[str, dict[str, Any], MCPToolExecution | None]] = []
        for tool_name, raw_args in calls:
            schema = TOOL_INPUT_SCHEMAS.get(tool_name)
            if schema is None:
                validated_calls.append(
                    (
                        tool_name,
                        raw_args,
                        MCPToolExecution(
                            tool_name=tool_name,
                            arguments=raw_args,
                            status="validation_error",
                            error_code="UNKNOWN_TOOL",
                            error=f"Tool '{tool_name}' is not allowed or registered.",
                            transport=self.transport,
                        ),
                    )
                )
                continue
            try:
                clean_args = schema(**raw_args).model_dump(exclude_none=True)
                validated_calls.append((tool_name, clean_args, None))
            except ValidationError as exc:
                validated_calls.append(
                    (
                        tool_name,
                        raw_args,
                        MCPToolExecution(
                            tool_name=tool_name,
                            arguments=raw_args,
                            status="validation_error",
                            error_code="VALIDATION_ERROR",
                            error=str(exc),
                            transport=self.transport,
                        ),
                    )
                )

        needs_session = any(err is None for _, _, err in validated_calls)
        if not needs_session:
            return [err for _, _, err in validated_calls if err is not None]

        attempt = 0
        while True:
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    async with self.session(
                        authenticated_customer_id=authenticated_customer_id
                    ) as sess:
                        batch_results: list[MCPToolExecution] = []
                        for tool_name, clean_args, pre_err in validated_calls:
                            if pre_err is not None:
                                batch_results.append(pre_err)
                                continue
                            t0 = time.perf_counter()
                            raw_res = await sess.call_tool(tool_name, arguments=clean_args)
                            latency = (time.perf_counter() - t0) * 1000.0
                            envelope = _extract_text_payload(raw_res)
                            if envelope.get("ok"):
                                batch_results.append(
                                    MCPToolExecution(
                                        tool_name=tool_name,
                                        arguments=clean_args,
                                        status="success",
                                        response=envelope.get("data"),
                                        latency_ms=latency,
                                        retry_count=attempt,
                                        transport=self.transport,
                                    )
                                )
                            else:
                                code = str(envelope.get("error_code", "TOOL_ERROR"))
                                status = "denied" if code == "AUTHORIZATION_DENIED" else "error"
                                batch_results.append(
                                    MCPToolExecution(
                                        tool_name=tool_name,
                                        arguments=clean_args,
                                        status=status,
                                        error_code=code,
                                        error=str(envelope.get("error", "Unknown error")),
                                        latency_ms=latency,
                                        retry_count=attempt,
                                        transport=self.transport,
                                    )
                                )
                        return batch_results
            except TimeoutError:
                if attempt < self.max_retries:
                    attempt += 1
                    continue
                for tool_name, clean_args, pre_err in validated_calls:
                    if pre_err is not None:
                        results.append(pre_err)
                    else:
                        results.append(
                            MCPToolExecution(
                                tool_name=tool_name,
                                arguments=clean_args,
                                status="timeout",
                                error_code="TIMEOUT",
                                error=f"MCP call exceeded {self.timeout_seconds}s timeout.",
                                retry_count=attempt,
                                transport=self.transport,
                            )
                        )
                return results
            except Exception as exc:
                if attempt < self.max_retries:
                    attempt += 1
                    await asyncio.sleep(0.2 * attempt)
                    continue
                logger.exception("MCP session failure after %d retries", attempt)
                for tool_name, clean_args, pre_err in validated_calls:
                    if pre_err is not None:
                        results.append(pre_err)
                    else:
                        results.append(
                            MCPToolExecution(
                                tool_name=tool_name,
                                arguments=clean_args,
                                status="error",
                                error_code="MCP_CONNECTION_ERROR",
                                error=str(exc),
                                retry_count=attempt,
                                transport=self.transport,
                            )
                        )
                return results

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        authenticated_customer_id: str | None = None,
    ) -> MCPToolExecution:
        """Convenience wrapper executing a single tool call via MCP."""
        batch = await self.call_tools_batch(
            [(tool_name, arguments)],
            authenticated_customer_id=authenticated_customer_id,
        )
        return batch[0]
