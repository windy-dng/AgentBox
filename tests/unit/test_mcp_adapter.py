import asyncio
import base64

import pytest

from agentbox.errors import BoxError
from agentbox.mcp_server import server


@pytest.mark.parametrize(
    "invalid",
    [
        "http://example.org/",
        "http://localhost.example.net:100",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "http://localhost:8000/api",
        "file:///data",
    ],
)
def test_mcp_rejects_nonlocal_runtime(monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    monkeypatch.setenv("AGENTBOX_BASE_URL", invalid)
    with pytest.raises(ValueError):
        server.endpoint()


def test_no_input_file_paths_or_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"count\n13\n"
    value = base64.b64encode(data).decode("ascii")
    assert server.decode_payload(value) == data
    for invalid in ("input.csv", "abc%", ""):
        with pytest.raises(ValueError):
            server.decode_payload(invalid)
    with pytest.raises(BoxError):
        asyncio.run(server.upload_file("any", "../state", value))
    with pytest.raises(BoxError):
        asyncio.run(server.download_file("any", "/etc/passwd"))
    monkeypatch.delenv("AGENTBOX_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="existing local tenant key"):
        asyncio.run(server.create_session())


@pytest.mark.mcp
def test_mcp_tool_registration() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    app = server.build_server()
    tools = asyncio.run(app.list_tools())
    assert {tool.name for tool in tools} == {
        "create_session",
        "execute_code",
        "upload_file",
        "download_file",
        "close_session",
    }
    assert all("api_key" not in tool.inputSchema.get("properties", {}) for tool in tools)
