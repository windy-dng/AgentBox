"""One client owns at most one sandbox. Explicit attach never creates a session."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import aclosing
from typing import Any, AsyncIterator, Iterator

import httpx

from agentbox.errors import BoxError


async def parse_sse(r: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data: list[str] = []
    event = "message"
    cursor = ""
    async for line in r.aiter_lines():
        if not line:
            if data:
                yield {"event": event, "id": cursor, "data": json.loads("\n".join(data))}
            event, data = "message", []
            continue
        key, _, val = line.partition(":")
        val = val.removeprefix(" ")
        if key == "event":
            event = val
        elif key == "id":
            cursor = val
        elif key == "data":
            data.append(val)


def ident(v: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", v):
        raise ValueError("Invalid identifier")
    return v


class AsyncAgentBox:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        *,
        retry_429: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 155,
    ) -> None:
        key = api_key or os.getenv("AGENTBOX_API_KEY", "")
        self.http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": "Bearer " + key} if key else {},
            transport=transport,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        )
        self.session_id = ""
        self.generation = 0
        self.retry = retry_429

    async def __aenter__(self) -> AsyncAgentBox:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def _send(
        self, method: str, path: str, stream: bool = False, **kwargs: Any
    ) -> httpx.Response:
        for attempt in range(4):
            r = await self.http.send(self.http.build_request(method, path, **kwargs), stream=stream)
            if r.is_success:
                return r
            await r.aread()
            await r.aclose()
            if r.status_code == 429 and self.retry and attempt < 3:
                try:
                    delay = float(r.headers.get("retry-after", 1))
                except ValueError:
                    delay = 1
                await asyncio.sleep(max(0.1, min(30, delay)))
                continue
            try:
                err = r.json()["error"]
            except (KeyError, TypeError, ValueError):
                err = {}
            raise BoxError(
                err.get("code", "HTTP_ERROR"),
                err.get("message", "HTTP request failed"),
                r.status_code,
            )
        raise RuntimeError("retry exhausted")

    @property
    def path(self) -> str:
        if not self.session_id:
            raise ValueError("Call create_session or attach first")
        return "/v1/sessions/" + ident(self.session_id)

    async def create_session(self, **kwargs: Any) -> dict[str, Any]:
        if self.session_id:
            raise RuntimeError("Detach or close current session first")
        res = (await self._send("POST", "/v1/sessions", json=kwargs)).json()
        self.session_id = res["session_id"]
        self.generation = res["generation"]
        return res

    async def attach(self, sid: str) -> dict[str, Any]:
        res = (await self._send("GET", "/v1/sessions/" + ident(sid))).json()
        self.session_id = sid
        self.generation = res["generation"]
        return res

    async def _events(self, r: httpx.Response, execution: bool) -> AsyncIterator[dict[str, Any]]:
        try:
            async for item in parse_sse(r):
                obj = item["data"]
                if execution and "generation" in obj:
                    self.generation = obj["generation"]
                yield obj if execution else item
        finally:
            await r.aclose()

    async def execute(self, code: str, timeout_s: float | None = None, stream: bool = False) -> Any:
        body = {"code": code, "timeout_s": timeout_s, "stream": stream}
        r = await self._send("POST", self.path + "/execute", stream=stream, json=body)
        if stream:
            return self._events(r, True)
        out = r.json()
        self.generation = out["generation"]
        return out

    async def interrupt(self) -> dict[str, Any]:
        return (await self._send("POST", self.path + "/interrupt")).json()

    async def restart(self) -> dict[str, Any]:
        v = (await self._send("POST", self.path + "/restart")).json()
        self.generation = v["generation"]
        return v

    async def inspect_vars(self) -> dict[str, Any]:
        return (await self._send("GET", self.path + "/variables")).json()

    async def upload(self, path: str, data: bytes) -> dict[str, Any]:
        return (
            await self._send(
                "POST", self.path + "/files", data={"path": path}, files={"file": ("input", data)}
            )
        ).json()

    async def upload_dataset(self, path: str, data: bytes) -> dict[str, Any]:
        return (
            await self._send(
                "POST", "/v1/datasets", data={"path": path}, files={"file": ("input", data)}
            )
        ).json()

    async def download(self, path: str) -> bytes:
        return (
            await self._send(
                "GET", self.path + "/files", params={"path": path.removeprefix("/workspace/")}
            )
        ).content

    async def list_files(self, directory: str = ".") -> list[dict[str, Any]]:
        return (
            await self._send("GET", self.path + "/files/list", params={"dir": directory})
        ).json()

    async def submit_task(
        self,
        payload: dict[str, Any],
        priority: str = "interactive",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return (
            await self._send(
                "POST",
                "/v1/tasks",
                json={"kind": "agent_run", "priority": priority, "payload": payload},
                headers={"Idempotency-Key": idempotency_key} if idempotency_key else {},
            )
        ).json()

    async def get_task(self, task_id: str) -> dict[str, Any]:
        return (await self._send("GET", "/v1/tasks/" + ident(task_id))).json()

    async def stream_task_events(
        self, task_id: str, last_event_id: str = "0-0"
    ) -> AsyncIterator[dict[str, Any]]:
        r = await self._send(
            "GET",
            "/v1/tasks/" + ident(task_id) + "/events",
            stream=True,
            headers={"Last-Event-ID": last_event_id},
        )
        async with aclosing(self._events(r, False)) as stream:
            async for evt in stream:
                yield evt

    async def close_session(self) -> None:
        if self.session_id:
            try:
                await self._send("DELETE", self.path)
            except BoxError as exc:
                if exc.status != 404:
                    raise
            self.session_id = ""

    async def aclose(self) -> None:
        await self.http.aclose()

    async def close(self) -> None:
        try:
            await self.close_session()
        finally:
            await self.aclose()


class AgentBox:
    """Synchronous context manager for scripts without an existing event loop."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._runner = asyncio.Runner()
        self.async_client = AsyncAgentBox(*args, **kwargs)

    def __enter__(self) -> AgentBox:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def session_id(self) -> str:
        return self.async_client.session_id

    @property
    def generation(self) -> int:
        return self.async_client.generation

    def _sync(self, stream: Any) -> Iterator[dict[str, Any]]:
        try:
            while True:
                yield self._runner.run(anext(stream))
        except StopAsyncIteration:
            return
        finally:
            self._runner.run(stream.aclose())

    def execute(self, code: str, timeout_s: float | None = None, stream: bool = False) -> Any:
        v = self._runner.run(self.async_client.execute(code, timeout_s, stream))
        return self._sync(v) if stream else v

    def stream_task_events(
        self, task_id: str, last_event_id: str = "0-0"
    ) -> Iterator[dict[str, Any]]:
        return self._sync(self.async_client.stream_task_events(task_id, last_event_id))

    def __getattr__(self, name: str) -> Any:
        if name not in {
            "upload",
            "upload_dataset",
            "create_session",
            "attach",
            "download",
            "submit_task",
            "get_task",
            "interrupt",
            "restart",
            "close_session",
            "list_files",
            "inspect_vars",
        }:
            raise AttributeError(name)

        def proxy(*args: Any, **kwargs: Any) -> Any:
            return self._runner.run(getattr(self.async_client, name)(*args, **kwargs))

        return proxy

    def close(self) -> None:
        try:
            self._runner.run(self.async_client.close())
        finally:
            self._runner.close()
