"""Worker/CodeAct protocol tests. No credentials, real inference or Python executor."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agentbox.config import Settings
from agentbox.queue import worker
from agentbox.queue.checkpoint import Checkpoint
from agentbox.queue.streams import Delivery


class SessionBoundary:
    def __init__(self) -> None:
        self.generation = 1
        self.session_id = ""
        self.cells: list[str] = []
        self.closed = False

    async def create_session(self) -> None:
        self.session_id = "s"

    async def attach(self, sid: str) -> None:
        self.session_id = sid

    async def execute(self, code: str, timeout_s: float | None = None) -> dict[str, Any]:
        self.cells.append(code)
        return {"status": "ok", "generation": 1, "stdout": "42\n"}

    async def inspect_vars(self) -> dict[str, Any]:
        return {}

    async def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        pass


class TaskBoundary:
    def __init__(self, mode: str) -> None:
        self.settings = Settings(agent_mode=mode, scripted=True)
        self.state = None
        self.events: list[str] = []
        self.results: list[dict[str, Any]] = []

    async def emit(self, d: Delivery, kind: str, data: dict[str, Any]) -> None:
        self.events.append(kind)

    async def load(self, d: Delivery) -> Checkpoint | None:
        return self.state

    async def save(self, d: Delivery, checkpoint: Checkpoint) -> None:
        self.state = Checkpoint.model_validate_json(checkpoint.encode())

    async def finish(self, d: Delivery, result: dict[str, Any]) -> bool:
        self.results.append(result)
        return True


@pytest.mark.parametrize("mode", ["tools", "codeblock"])
def test_scripted_worker_resumes_saved_final(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    async def scenario() -> None:
        delivery = Delivery(
            "t",
            "st",
            "0-1",
            "a",
            1,
            {"tenant": "tenant", "payload": {"question": "answer 6 times 7"}},
        )
        client = SessionBoundary()
        q = TaskBoundary(mode)
        monkeypatch.setattr(worker, "make_client", lambda *_: client)
        await worker.process(q, delivery)
        assert client.closed and client.cells == [
            "print(6*7)" if mode == "tools" else "print(6*7)\n"
        ]
        assert q.events == ["step", "code", "observation", "step", "answer"]
        saved = q.results[0]
        assert saved["scripted"] is True
        assert saved["status"] == "succeeded"
        assert saved["answer"] == "@answer[42]"
        assert saved["steps"] == 2
        await worker.process(q, delivery)
        assert q.results[1] == saved
        assert len(client.cells) == 1

    asyncio.run(scenario())
