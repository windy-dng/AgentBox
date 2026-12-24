"""Use the same Docker runtime directly. No server, auth tokens or Redis needed."""

from __future__ import annotations

from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from agentbox.agent.ollama import LocalOllama
from agentbox.api.sse import aggregate
from agentbox.config import Settings
from agentbox.runtime.session_manager import SessionManager


@dataclass
class Embedded:
    manager: SessionManager
    model: LocalOllama
    identity: dict
    cfg: Settings
    protocol: str
    run_id: str

    def session(self) -> LocalSession:
        return LocalSession(self.manager)


class LocalSession:
    """One private cold container per question, destroyed before recording results."""

    tenant = "eval"

    def __init__(self, manager: SessionManager):
        self.manager = manager
        self.session_id = ""
        self.generation = 0

    async def __aenter__(self) -> LocalSession:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self.session_id:
            await self.manager.close(self.tenant, self.session_id)

    async def create_session(self) -> None:
        row = await self.manager.create(self.tenant)
        self.session_id = row["session_id"]
        self.generation = row["generation"]

    async def upload(self, path: str, data: bytes) -> None:
        await self.manager.upload(self.tenant, self.session_id, path, data)

    async def execute(self, code: str, timeout_s: float | None = None) -> dict:
        async with aclosing(
            self.manager.stream(self.tenant, self.session_id, code, timeout_s)
        ) as stream:
            result = await aggregate(stream)
        self.generation = result["generation"]
        return result

    async def inspect_vars(self) -> dict:
        return await self.manager.inspect_vars(self.tenant, self.session_id)
