"""Persistent Docker hijacked exec stream. No replay of commands with unknown outcome."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any
from uuid import uuid4


class FrameReader:
    """Read one stdout line at a time, retaining surplus bytes across Docker frames."""

    def __init__(self, sock: Any, max_line: int):
        self.sock = sock
        self.buffer = bytearray()
        self.max_line = max_line

    def read_exact(self, size: int, until: float) -> bytes:
        buf = bytearray()
        while len(buf) < size:
            remaining = until - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("bridge deadline")
            self.sock.settimeout(remaining)
            # docker-py on Windows applies its named-pipe timeout to recv_into.
            count = min(65536, size - len(buf))
            if hasattr(self.sock, "recv_into"):
                target = bytearray(count)
                n = self.sock.recv_into(target)
                chunk = target[:n]
            else:
                chunk = self.sock.recv(count)
            if not chunk:
                raise EOFError("bridge closed")
            buf.extend(chunk)
        return bytes(buf)

    def line(self, until: float) -> bytes:
        while True:
            end = self.buffer.find(b"\n")
            if end >= 0:
                if end > self.max_line:
                    raise ValueError("oversized event")
                result = self.buffer[:end]
                del self.buffer[: end + 1]
                return bytes(result)
            stream, size = struct.unpack(">BxxxI", self.read_exact(8, until))
            if size > self.max_line or stream not in (1, 2):
                raise ValueError("invalid Docker frame")
            payload = self.read_exact(size, until)
            if stream == 1:
                self.buffer.extend(payload)
                if len(self.buffer) > self.max_line and b"\n" not in self.buffer:
                    raise ValueError("oversized event")


class ExecBridge:
    def __init__(self, container: Any, cap: int):
        self.container = container
        self.cap = cap
        self.raw = None
        self.reader: FrameReader | None = None

    def connect(self) -> None:
        api = self.container.client.api
        request = api.exec_create(
            self.container.id,
            ["python", "-I", "-u", "/opt/agentbox/bridge.py"],
            user="1000:1000",
            stdin=True,
            tty=False,
        )
        self.raw = api.exec_start(request["Id"], socket=True, tty=False)
        sock = getattr(self.raw, "_sock", self.raw)
        self.reader = FrameReader(sock, self.cap * 6 + 1024**2)

    def close(self) -> None:
        if self.reader:
            with suppress(Exception):
                self.reader.sock.shutdown(socket.SHUT_RDWR)
        if self.raw:
            with suppress(Exception):
                self.raw.close()
        self.raw = self.reader = None

    async def events(self, op: str, budget: float, **fields: Any) -> AsyncIterator[dict[str, Any]]:
        rid = uuid4().hex
        if not self.reader:
            await asyncio.to_thread(self.connect)
        reader = self.reader
        if reader is None:
            raise EOFError("bridge unavailable")
        payload = json.dumps(dict(id=rid, op=op, **fields)).encode() + b"\n"
        until = time.monotonic() + budget
        reader.sock.settimeout(budget)
        await asyncio.to_thread(reader.sock.sendall, payload)
        while True:
            raw = await asyncio.to_thread(reader.line, until)
            event = json.loads(raw)
            if event["id"] != rid:
                raise ValueError("bridge request id mismatch")
            yield event
            if event["type"] == "done":
                break

    async def command(self, op: str, budget: float = 50) -> dict[str, Any]:
        async for event in self.events(op, budget):
            if event["type"] == "done":
                if event["status"] != "ok":
                    raise RuntimeError(f"{op} failed")
                return event
        raise EOFError("missing done event")

    async def interrupt(self) -> None:
        # Independent, bounded command: the main connection is reading execution events.
        result = await asyncio.to_thread(
            self.container.exec_run,
            ["python", "-I", "/opt/agentbox/bridge.py", "--interrupt"],
            user="1000:1000",
        )
        if result.exit_code != 0:
            raise RuntimeError("interrupt failed")

    async def reconnect(self) -> int:
        self.close()
        for attempt in range(3):
            try:
                return int((await self.command("ping", 8))["generation"])
            except Exception:
                self.close()
                if attempt == 2:
                    raise
                await asyncio.sleep(0.15 * 2**attempt)
        raise RuntimeError("bridge not available")
