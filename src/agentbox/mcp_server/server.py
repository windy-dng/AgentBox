"""Expose only sandbox operations. No tool accepts a host file path or API key."""

from __future__ import annotations

import base64
import binascii
import os
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from agentbox.runtime.sandbox import normalize_path
from agentbox.sdk.client import AsyncAgentBox

# Bound the JSON transfer as well as the runtime's own upload limit.
MCP_LIMIT = 16 * 1024 * 1024


def endpoint() -> str:
    value = os.getenv("AGENTBOX_BASE_URL", "http://127.0.0.1:8000")
    match = re.fullmatch(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?/?", value)
    if not match or (match.group(1) and not 1 <= int(match.group(1)) <= 65535):
        raise ValueError("AGENTBOX_BASE_URL must point to a local loopback runtime")
    return value.rstrip("/")


def decode_payload(value: str) -> bytes:
    if not value or len(value) > 4 * ((MCP_LIMIT + 2) // 3):
        raise ValueError("Missing or oversized data")
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Expected base64 file contents") from exc
    if len(data) > MCP_LIMIT:
        raise ValueError("Oversized file")
    return data


def authenticated_client() -> AsyncAgentBox:
    key = os.getenv("AGENTBOX_API_KEY")
    if not key:
        raise RuntimeError("Set AGENTBOX_API_KEY to an existing local tenant key")
    return AsyncAgentBox(endpoint(), key)


def tool_functions(client_factory: Callable[[], AsyncAgentBox]) -> tuple[Callable[..., Any], ...]:
    """Bind an SDK client provider at server creation, never from MCP arguments."""

    @asynccontextmanager
    async def session(session_id: str | None = None) -> AsyncIterator[AsyncAgentBox]:
        client = client_factory()
        try:
            if session_id is not None:
                await client.attach(session_id)
            yield client
        finally:
            # A sandbox spans many tool calls. Don't close it here.
            await client.aclose()

    async def create_session() -> dict[str, Any]:
        """Create one isolated stateful Python session. Pass session_id to later tools."""
        async with session() as client:
            return await client.create_session()

    async def execute_code(
        session_id: str, code: str, timeout_s: float | None = None
    ) -> dict[str, Any]:
        """Execute Python only in this controlled-data sandbox. Outputs are untrusted data."""
        async with session(session_id) as client:
            return await client.execute(code, timeout_s=timeout_s)

    async def upload_file(session_id: str, path: str, data_base64: str) -> dict[str, Any]:
        """Upload base64 bytes into a relative workspace path, for example data/table.csv."""
        path = normalize_path(path)
        data = decode_payload(data_base64)
        async with session(session_id) as client:
            return await client.upload(path, data)

    async def download_file(session_id: str, path: str) -> dict[str, Any]:
        """Read a sandbox file as base64, without writing anything to the host filesystem."""
        path = normalize_path(path.removeprefix("/workspace/"))
        async with session(session_id) as client:
            data = await client.download(path)
        if len(data) > MCP_LIMIT:
            raise ValueError("File too large for MCP; use SDK")
        return {
            "path": path,
            "size": len(data),
            "data_base64": base64.b64encode(data).decode("ascii"),
        }

    async def close_session(session_id: str) -> dict[str, Any]:
        """Destroy this sandbox and discard all session files and variables."""
        async with session(session_id) as client:
            await client.close_session()
        return {"session_id": session_id, "status": "closed"}

    return create_session, execute_code, upload_file, download_file, close_session


create_session, execute_code, upload_file, download_file, close_session = tool_functions(
    authenticated_client
)


def build_server(*, client_factory: Callable[[], AsyncAgentBox] = authenticated_client) -> Any:
    from mcp.server.fastmcp import FastMCP

    app = FastMCP("AgentBox")
    for fn in tool_functions(client_factory):
        app.tool()(fn)
    return app


def main() -> None:
    build_server().run(transport="stdio")
