"""Offline checks for fixture boundaries, response parsing and tool schemas."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbox.mcp_server import server
from scripts import mcp_acceptance as probe


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid:1234",
        "http://127.0.0.1:1234@outside.invalid",
        "http://127.0.0.1:1234/path",
        "http://127.0.0.1:1234?param",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:80",
        "http://127.0.0.1",
    ],
)
def test_reject_non_fixture_url_before_spawning(url: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        asyncio.run(probe.run_acceptance(url))


def test_child_runs_in_isolated_environment() -> None:
    args = probe.child_args("--client", "http://127.0.0.1:42880", None)
    assert args[:2] == ["-B", "-I"]
    assert Path(args[2]).name == "mcp_acceptance.py"
    assert not {
        "AGENTBOX_API_KEY",
        "AGENTBOX_API_KEYS",
        "OPENAI_API_KEY",
        "PYTHONPATH",
        "HTTP_PROXY",
    }.intersection(probe.child_env())


def test_tools_cannot_override_provider_and_default_requires_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGENTBOX_API_KEY", raising=False)
    tools = server.tool_functions(server.authenticated_client)
    assert {fn.__name__ for fn in tools} == set(probe.TOOLS)
    for fn in tools:
        parameters = set(inspect.signature(fn).parameters)
        assert parameters - {"timeout_s"} == probe.TOOLS[fn.__name__]
    with pytest.raises(RuntimeError, match="existing local tenant"):
        asyncio.run(tools[0]())


def test_tool_list_rejects_new_parameter_or_missing_tool() -> None:
    entries = [
        SimpleNamespace(
            name=k,
            inputSchema={
                "type": "object",
                "required": sorted(v),
                "properties": dict.fromkeys(v | ({"timeout_s"} if k == "execute_code" else set())),
            },
        )
        for k, v in probe.TOOLS.items()
    ]
    probe.check_tools(entries)
    with pytest.raises(ValueError, match="inventory"):
        probe.check_tools(entries[:-1])
    entries[0].inputSchema["properties"]["client_factory"] = {}
    with pytest.raises(ValueError, match="schema"):
        probe.check_tools(entries)


def test_parse_legacy_and_structured_content_without_trusting_tool_errors() -> None:
    payload = {"status": "ok", "stdout": "10\n"}
    assert probe.unpack(SimpleNamespace(isError=False, structuredContent=payload)) == payload
    text = SimpleNamespace(type="text", text=json.dumps(payload))
    assert probe.unpack(SimpleNamespace(isError=False, content=[text])) == payload
    with pytest.raises(ValueError, match="failed"):
        probe.unpack(SimpleNamespace(isError=True, structuredContent=payload))
