"""Use only a disposable, explicitly selected Redis 7 instance."""

from __future__ import annotations

import asyncio
import os
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import pytest

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.queue.checkpoint import Checkpoint
from agentbox.queue.streams import GROUP, LostLease, TaskQueue

pytestmark = pytest.mark.redis


async def exercise(redis: Any) -> None:
    ns = "abtest_" + uuid4().hex
    cfg = Settings(
        namespace=ns,
        admission_enabled=True,
        max_queue_depth=2,
        rate_limit_burst=100,
        claim_idle_ms=80,
        max_attempts=2,
    )
    q = TaskQueue(cfg, redis)
    body = {"payload": {"question": "count records"}}
    try:
        await q.start()
        batch = await q.submit("team", {"priority": "batch", **body})
        jobs = await asyncio.gather(*(q.submit("team", body, "one") for _ in range(8)))
        assert len({j["task_id"] for j in jobs}) == 1
        assert sum(int(not j["deduplicated"]) for j in jobs) == 1
        with pytest.raises(BoxError) as full:
            await q.submit("team", body)
        assert full.value.code == "CAPACITY_EXCEEDED"
        a = await q.receive("worker_a", block_ms=0)
        assert a and a.tid == jobs[0]["task_id"]
        await q.renew(a)
        cp = Checkpoint(session_id="session", generation=1, state={"steps": 1})
        await q.save(a, cp)
        # The consumer disappears without XACK (same PEL state as a lost worker).
        await asyncio.sleep(0.12)
        claim = await redis.xautoclaim(
            a.stream, GROUP, "worker_b", cfg.claim_idle_ms, "0-0", count=1
        )
        assert claim[1] and claim[1][0][0] == a.entry
        # The pending owner has changed, but the task hash has not. A must not
        # be able to acknowledge the entry, emit stale progress or save a cell.
        with pytest.raises(LostLease):
            await q.save(a, cp)
        with pytest.raises(LostLease):
            await q.emit(a, "step", {"step": 999})
        assert not await q.finish(a, {"status": "failed"})
        b = await q._begin("worker_b", a.stream, *claim[1][0])
        assert b and b.tid == a.tid and b.attempt == 2
        assert (await q.load(b)) == cp
        with pytest.raises(LostLease):
            await q.save(a, cp)
        with pytest.raises(LostLease):
            await q.renew(a)
        assert not await q.finish(a, {"status": "failed"})
        assert await q.finish(b, {"status": "succeeded", "answer": "42"})
        assert not await q.finish(b, {"status": "failed"})
        assert (await q.get("team", a.tid))["result"]["answer"] == "42"
        events = [e async for e in q.events("team", a.tid)]
        assert [e[1] for e in events] == ["queued", "running", "running", "done"]
        assert [e async for e in q.events("team", a.tid, events[-2][0])] == events[-1:]
        assert await q.load(b) is None
        c = await q.receive("worker_a", block_ms=0)
        assert c and c.tid == batch["task_id"]
        for worker in ["worker_b", "worker_c"]:
            await asyncio.sleep(0.12)
            final = await q.receive(worker, block_ms=0)
        assert final is None
        assert (await q.get("team", c.tid))["status"] == "dead"
        assert await redis.xlen(q.stream("dead")) == 1
        assert await redis.xlen(q.stream("interactive")) == await redis.xlen(q.stream("batch")) == 0
    finally:
        keys = [key async for key in redis.scan_iter(match=ns + ":*")]
        if keys:
            await redis.delete(*keys)
        await redis.aclose()


def test_reclaim_result_fence_priority_events_and_dlq() -> None:
    url = os.environ.get("AGENTBOX_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set AGENTBOX_TEST_REDIS_URL to a disposable local Redis 7 instance")
    assert urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1", "redis")
    from redis.asyncio import Redis

    asyncio.run(exercise(Redis.from_url(url, decode_responses=True)))
