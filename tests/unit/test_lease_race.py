"""Controlled interleavings on Redis-compatible test doubles, never a live service."""

import asyncio

import pytest

from agentbox.config import Settings
from agentbox.queue import worker
from agentbox.queue.checkpoint import Checkpoint
from agentbox.queue.streams import GROUP, LostLease, TaskQueue


@pytest.mark.parametrize("op", ["save", "emit", "finish"])
def test_claim_before_attempt_update(op):
    async def run():
        db = pytest.importorskip("fakeredis.aioredis").FakeRedis(decode_responses=True)
        queue = TaskQueue(Settings(namespace="handoff"), db)
        await queue.start()
        await queue.submit("one", {"payload": {"question": "sum"}})
        a = await queue.receive("a", block_ms=0)
        assert a
        cp = Checkpoint(session_id="former", generation=3, state={"steps": 2})
        await queue.save(a, cp)
        # Pause B between XAUTOCLAIM and its attempt update, leaving the task hash stale.
        claimed = await db.xautoclaim(a.stream, GROUP, "b", 0, "0-0", count=1)
        assert claimed[1][0][0] == a.entry
        if op == "save":
            with pytest.raises(LostLease):
                await queue.save(a, cp.model_copy(update={"dirty": True}))
        elif op == "emit":
            with pytest.raises(LostLease):
                await queue.emit(a, "step", {"step": 400})
        else:
            assert not await queue.finish(a, {"status": "succeeded", "answer": "stale"})
        b = await queue._begin("b", a.stream, *claimed[1][0])
        assert b and b.attempt == 2 and await queue.load(b) == cp
        await queue.renew(b)
        assert await queue.finish(b, {"status": "succeeded", "answer": "new"})
        assert (await queue.get("one", b.tid))["result"]["answer"] == "new"
        assert [e[1] async for e in queue.events("one", a.tid)] == [
            "queued",
            "running",
            "running",
            "done",
        ]
        await db.aclose()

    asyncio.run(run())


def test_renewal_does_not_cancel_cleanup(monkeypatch):
    async def run():
        db = pytest.importorskip("fakeredis.aioredis").FakeRedis(decode_responses=True)
        queue = TaskQueue(Settings(namespace="cleanup", scripted=True, claim_idle_ms=30), db)
        await queue.start()
        await queue.submit("one", {"payload": {"question": "answer"}})
        d = await queue.receive("a", block_ms=0)
        assert d
        closing, closed = asyncio.Event(), asyncio.Event()

        class Client:
            session_id = "local"
            generation = 1

            async def create_session(self):
                pass

            async def execute(self, *args, **kwargs):
                return {"stdout": "42", "status": "ok", "generation": 1}

            async def inspect_vars(self):
                return {}

            async def close(self):
                closing.set()
                await asyncio.sleep(0.04)
                closed.set()

        async def renew(*args):
            await closing.wait()
            raise LostLease("already acknowledged")

        monkeypatch.setattr(queue, "renew", renew)
        monkeypatch.setattr(worker, "make_client", lambda *a: Client())
        await asyncio.wait_for(worker.run_delivery(queue, d), 3)
        assert closed.is_set()
        assert (await queue.get("one", d.tid))["status"] == "succeeded"
        await db.aclose()

    asyncio.run(run())
