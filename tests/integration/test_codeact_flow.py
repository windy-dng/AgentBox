"""Exercise upload -> task -> Worker -> CodeAct -> observation -> repair -> events.

Default case uses fixed fixtures, never runs code on the host. The opt-in Docker
case repeats the exact contract against a real IPython session. All use a fixed model. A separate dual-service case uses a disposable Redis 7.
"""

import asyncio
import csv
import io
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from agentbox.agent.llm_client import ScriptedLLM, scripted_call
from agentbox.agent.prompts import preview_code
from agentbox.api.app import create_app, tenant_for
from agentbox.config import Settings
from agentbox.eval.scorer import score
from agentbox.queue import worker
from agentbox.queue.streams import TaskQueue
from agentbox.sdk import AsyncAgentBox

DATA = b"city,n\nA,3\nB,7\n"
FIRST = (
    "import pandas as pd\ndf=pd.read_csv('/workspace/data/cities.csv')\nprint(df['wrong'].sum())"
)
REPAIR = "print(df['n'].sum())"


class FixedKernel:
    """Only three exact messages accepted. No eval/exec or generated source interpretation."""

    def __init__(self):
        self.filename = ""
        self.loaded = False
        self.closed = False

    async def create(self, *args):
        return {"session_id": "fixture", "generation": 1}

    async def upload(self, tenant, sid, path, data):
        assert data == DATA and path == "data/cities.csv"
        self.filename = path
        return {"size": len(data)}

    async def stream(self, tenant, sid, code, timeout):
        assert self.filename == "data/cities.csv"
        status = "ok"
        if code == preview_code(["cities.csv"]):
            yield {"type": "stream", "name": "stdout", "text": "cities.csv: city,n"}
        elif code == FIRST:
            self.loaded = True
            status = "error"
            yield {"type": "error", "ename": "KeyError", "evalue": "wrong", "traceback": []}
        elif code == REPAIR:
            assert self.loaded
            yield {"type": "stream", "name": "stdout", "text": "10\n"}
        else:
            raise AssertionError("Unexpected fixture cell")
        yield {"type": "done", "status": status, "generation": 1, "truncated": False}

    async def inspect_vars(self, *args):
        assert self.loaded
        return {"df": {"type": "DataFrame", "shape": [2, 2]}}

    async def close(self, *args):
        self.closed = True


async def exercise(tmp_path, monkeypatch, real_kernel=False, db=None):
    if db is None:
        db = pytest.importorskip("fakeredis.aioredis").FakeRedis(decode_responses=True)
    cfg = Settings(
        data_dir=tmp_path,
        namespace="flow" + uuid4().hex,
        pool_enabled=False,
        scripted=True,
        agent_mode="tools",
        error_feedback=True,
        context_strategy="structured",
    )
    manager = FixedKernel()
    if real_kernel:
        from agentbox.runtime.session_manager import SessionManager

        manager = SessionManager(cfg)
        await manager.start()
    try:
        queue = TaskQueue(cfg, db)
        await queue.start()
        app = create_app(cfg, manager=manager, queue=queue)
        app.dependency_overrides[tenant_for] = lambda: "local"

        def client(*args):
            return AsyncAgentBox(transport=httpx.ASGITransport(app=app))

        llm = ScriptedLLM(
            [scripted_call(FIRST, "a"), scripted_call(REPAIR, "b"), "ten", "@total[10]"]
        )
        monkeypatch.setattr(worker, "make_client", client)
        monkeypatch.setattr(worker, "make_llm", lambda *args: llm)
        async with client() as sdk:
            await sdk.upload_dataset("cities.csv", DATA)
            payload = {
                "question": "求 n 列之和",
                "files": ["cities.csv"],
                "format": "@total[value]",
            }
            job = await sdk.submit_task(payload, idempotency_key="test-flow")
            tid = job["task_id"]
            delivery = await queue.receive("local-worker", block_ms=0)
            assert delivery and delivery.tid == tid
            await worker.run_delivery(queue, delivery)
            result = (await sdk.get_task(tid))["result"]
            events = [x["event"] async for x in sdk.stream_task_events(tid)]
            assert events[-1] == "done" and events.count("observation") == 2
            assert "format_correction" in events and "preview" in events
            assert "cities.csv" in llm.calls[0]["messages"][-1]["content"]
            feedback = llm.calls[1]["messages"][-1]
            assert feedback["tool_call_id"] == "a" and "KeyError" in feedback["content"]
            repaired = llm.calls[2]["messages"][-1]
            assert repaired["tool_call_id"] == "b"
            assert result["trace"][1]["status"] == "ok"
            assert result["trace"][1]["observation"] == repaired["content"]
            assert result["execution_errors"] == result["format_corrections"] == 1
            assert result["scripted"] and not result["usage_complete"]
            assert (
                result["status"] == "succeeded" and result["verification"] == "format_checked_only"
            )
            total = sum(int(r["n"]) for r in csv.DictReader(io.StringIO(DATA.decode())))
            assert repaired["content"].splitlines()[:2] == ["status=ok", f"stdout: {total}"]
            assert score(result["answer"], [["total", str(total)]])["correct"]
            assert (await sdk.submit_task(payload, idempotency_key="test-flow"))["task_id"] == tid
            assert await queue.load(delivery) is None
            if not real_kernel:
                assert manager.closed
    finally:
        if real_kernel:
            await manager.shutdown()
        await db.aclose()


def test_scripted_worker_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    asyncio.run(exercise(tmp_path, monkeypatch))


@pytest.mark.docker
@pytest.mark.skipif(
    os.getenv("AGENTBOX_RUN_DOCKER") != "1", reason="Needs an isolated Linux Docker runtime"
)
def test_scripted_worker_ipython(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    asyncio.run(exercise(tmp_path, monkeypatch, real_kernel=True))


@pytest.mark.docker
@pytest.mark.redis
@pytest.mark.skipif(
    os.getenv("AGENTBOX_RUN_DOCKER") != "1" or not os.getenv("AGENTBOX_TEST_REDIS_URL"),
    reason="Needs isolated test Redis and Linux Docker engine",
)
def test_scripted_worker_live_services(tmp_path, monkeypatch):
    from urllib.parse import urlsplit

    from redis.asyncio import Redis

    async def run():
        url = os.environ["AGENTBOX_TEST_REDIS_URL"]
        assert urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")
        db = Redis.from_url(url, decode_responses=True)
        # exercise() assigns a fresh UUID namespace and closes the connection.
        await exercise(tmp_path, monkeypatch, real_kernel=True, db=db)

    asyncio.run(run())
