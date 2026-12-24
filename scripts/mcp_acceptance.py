"""Official MCP stdio acceptance against an isolated, unauthenticated loopback fixture only.

run_acceptance is called by the local verifier while its disposable FastAPI server runs.
The default MCP entrypoint continues to require an existing tenant credential.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
TOOLS = {
    "create_session": set(),
    "execute_code": {"session_id", "code"},
    "upload_file": {"session_id", "path", "data_base64"},
    "download_file": {"session_id", "path"},
    "close_session": {"session_id"},
}
CSV = b"group,value\nA,3\nB,7\n"
OUTPUT = b"10\n"


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def fixture_url(url: str) -> str:
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9]\d{0,4})", url, re.ASCII)
    if not match or not 1024 <= int(match[1]) <= 65535:
        raise ValueError("Expected disposable loopback runtime on an explicit high port")
    return url


def child_env() -> dict[str, str]:
    keep = {
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "SYSTEMDRIVE",
        "USERPROFILE",
        "HOME",
        "LD_LIBRARY_PATH",
    }
    return {k: v for k, v in os.environ.items() if k.upper() in keep}


def check_tools(entries: list[Any]) -> None:
    require(
        len(entries) == len(TOOLS) and {t.name for t in entries} == TOOLS.keys(),
        "Wrong MCP tool inventory",
    )
    for t in entries:
        schema = t.inputSchema
        required = TOOLS[t.name]
        optional = {"timeout_s"} if t.name == "execute_code" else set()
        require(
            schema.get("type") == "object"
            and set(schema.get("required", [])) == required
            and set(schema.get("properties", {})) == required | optional,
            "Wrong MCP input schema for " + t.name,
        )


def unpack(result: Any) -> dict[str, Any]:
    require(not result.isError, "MCP tool failed")
    payload = getattr(result, "structuredContent", None)
    if payload is None:
        require(
            len(result.content) == 1 and result.content[0].type == "text",
            "Unexpected tool response",
        )
        payload = json.loads(result.content[0].text)
    require(isinstance(payload, dict), "Expected object output")
    return payload


def child_args(mode: str, base_url: str, extra_site: str | None) -> list[str]:
    args = ["-B", "-I", str(HERE), mode, fixture_url(base_url)]
    if extra_site:
        site = Path(extra_site).resolve(strict=True)
        require(
            site.is_dir() and site.name == "site-packages" and (site / "mcp").is_dir(),
            "Expected preinstalled MCP in site-packages",
        )
        args.extend(["--extra-site", str(site)])
    return args


async def run_acceptance(base_url: str, *, extra_site: str | None = None) -> dict[str, Any]:
    """Keep optional packages, service environment and stdio child lifetime isolated."""
    args = child_args("--client", base_url, extra_site)
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        *args,
        cwd=HERE.parent,
        env=child_env(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, _ = await proc.communicate()
    finally:
        if proc.returncode is None:
            proc.terminate()
            await proc.wait()
    if not stdout.strip():
        raise RuntimeError("MCP client exited before producing an acceptance record")
    record = json.loads(stdout.decode("utf-8"))
    if proc.returncode != 0 or record.get("status") != "passed":
        raise RuntimeError("MCP client did not pass: " + str(record.get("error_type")))
    return record


async def exercise(client: Any) -> dict[str, Any]:
    hello = await client.initialize()
    require(hello.serverInfo.name == "AgentBox", "Unexpected MCP server")
    listing = await client.list_tools()
    check_tools(listing.tools)
    calls = []

    async def tool(name: str, **args: Any) -> dict[str, Any]:
        result = unpack(await client.call_tool(name, arguments=args))
        calls.append(name)
        return result

    created = await tool("create_session")
    sid = created["session_id"]
    generation = created["generation"]
    try:
        require(created["status"] == "ready", "Session creation failed")
        filename = "data/mcp.csv"
        uploaded = await tool(
            "upload_file",
            session_id=sid,
            path=filename,
            data_base64=base64.b64encode(CSV).decode("ascii"),
        )
        require(
            uploaded["size"] == len(CSV) and uploaded["path"] == filename,
            "Uploaded file metadata mismatch",
        )
        first = await tool(
            "execute_code",
            session_id=sid,
            code=(
                "import csv\nfrom pathlib import Path\n"
                "with Path('/workspace/data/mcp.csv').open(encoding='utf8') as f:\n"
                "    mcp_values = [int(row['value']) for row in csv.DictReader(f)]\n"
                "print(len(mcp_values))"
            ),
        )
        require(
            first["status"] == "ok"
            and first["stdout"].strip() == "2"
            and first["generation"] == generation,
            "Unexpected CSV result",
        )
        second = await tool(
            "execute_code",
            session_id=sid,
            code=(
                "mcp_total = sum(mcp_values)\n"
                "Path('/workspace/mcp-total.txt').write_text(str(mcp_total)+'\\n', encoding='utf8')\n"
                "print(mcp_total)"
            ),
        )
        require(
            second["status"] == "ok"
            and second["stdout"].strip() == "10"
            and second["generation"] == generation,
            "Cross-call state mismatch",
        )
        for path, expected in [(filename, CSV), ("mcp-total.txt", OUTPUT)]:
            downloaded = await tool("download_file", session_id=sid, path=path)
            require(
                downloaded["path"] == path
                and downloaded["size"] == len(expected)
                and base64.b64decode(downloaded["data_base64"], validate=True) == expected,
                "Binary roundtrip mismatch",
            )
        refused = await client.call_tool(
            "download_file", arguments={"session_id": sid, "path": "../closed"}
        )
        require(refused.isError is True, "Invalid workspace path accepted")
    finally:
        closed = await tool("close_session", session_id=sid)
        require(closed == {"session_id": sid, "status": "closed"}, "Invalid close response")
    stale = await client.call_tool("download_file", arguments={"session_id": sid, "path": filename})
    require(stale.isError is True, "Closed session still readable")
    return {
        "status": "passed",
        "client": "mcp.ClientSession",
        "server": "FastMCP",
        "transport": "stdio",
        "mcp_version": version("mcp"),
        "protocol_version": hello.protocolVersion,
        "tools": sorted(TOOLS),
        "successful_calls": calls,
        "fixture_auth": "injected_test_tenant_no_credential",
        "row_count": int(first["stdout"]),
        "total": int(second["stdout"]),
        "generation": generation,
        "state_retained": True,
        "input_sha256": hashlib.sha256(CSV).hexdigest(),
        "output_sha256": hashlib.sha256(OUTPUT).hexdigest(),
        "invalid_path_rejected": True,
        "closed_session_rejected": True,
        "session_id": sid,
    }


async def official_client(base_url: str, extra_site: str | None) -> dict[str, Any]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=child_args("--server", base_url, extra_site),
        env=child_env(),
        cwd=str(HERE.parent),
    )
    async with asyncio.timeout(240), stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            record = await exercise(session)
    from agentbox.errors import BoxError
    from agentbox.sdk.client import AsyncAgentBox

    check = AsyncAgentBox(base_url)
    try:
        try:
            await check.attach(record.pop("session_id"))
        except BoxError as exc:
            require(exc.status == 404 and exc.code == "NOT_FOUND", "Unexpected close status")
            record["post_close_http_status"] = exc.status
        else:
            raise ValueError("Closed session still accessible through SDK")
    finally:
        await check.aclose()
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--client", type=fixture_url)
    modes.add_argument("--server", type=fixture_url)
    parser.add_argument("--extra-site")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    if args.extra_site:
        require(sys.flags.dont_write_bytecode and sys.flags.isolated, "Use -B -I with --extra-site")
        candidate = Path(args.extra_site).resolve(strict=True)
        require(candidate.name == "site-packages" and (candidate / "mcp").is_dir(), "Missing SDK")
        # Do not process other environments' startup hooks, .pth files or application code.
        sys.path.append(str(candidate))
    from agentbox.mcp_server.server import build_server
    from agentbox.sdk.client import AsyncAgentBox

    if args.check:
        check_tools(asyncio.run(build_server().list_tools()))
        print(
            json.dumps(
                {"mode": "registration_only", "mcp_version": version("mcp"), "tools": sorted(TOOLS)}
            )
        )
        return 0
    require("AGENTBOX_API_KEY" not in os.environ, "No credential permitted for this test")
    if args.server:
        build_server(client_factory=lambda: AsyncAgentBox(args.server)).run(transport="stdio")
        return 0
    try:
        record = asyncio.run(official_client(args.client, args.extra_site))
    except Exception as exc:
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        return 1
    print(json.dumps(record, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
