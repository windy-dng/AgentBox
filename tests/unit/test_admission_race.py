"""Force the race between the first idempotency read and a negative decision."""

import asyncio
from typing import Any

import pytest

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.queue.streams import TaskQueue


@pytest.mark.parametrize("capacity,burst", [(1, 30), (10, 1)])
def test_duplicate_racing_last_slot_or_token(capacity: int, burst: int) -> None:
    fake = pytest.importorskip("fakeredis.aioredis")

    async def run() -> None:
        db = fake.FakeRedis(decode_responses=True)
        cfg = Settings(
            namespace="race", max_queue_depth=capacity, rate_limit_burst=burst, rate_limit_rps=0.001
        )
        first_read, release = asyncio.Event(), asyncio.Event()

        class Interleaving:
            def pipeline(self, transaction: bool) -> Any:
                pipe = db.pipeline(transaction=transaction)
                get = pipe.get

                async def pause(key: str) -> Any:
                    v = await get(key)
                    if not first_read.is_set():
                        first_read.set()
                        await release.wait()
                    return v

                pipe.get = pause
                return pipe

        slow = TaskQueue(cfg, Interleaving())
        fast = TaskQueue(cfg, db)
        body = {"payload": {"question": "Rows?"}}
        await fast.start()
        pending = asyncio.create_task(slow.submit("one", body, "same"))
        await asyncio.wait_for(first_read.wait(), 3)
        won = await fast.submit("one", body, "same")
        release.set()
        assert await pending == {"task_id": won["task_id"], "deduplicated": True}
        assert await db.xlen(fast.stream("interactive")) == 1
        with pytest.raises(BoxError) as err:
            await fast.submit("one", body, "another")
        assert err.value.status == 429
        await db.aclose()

    asyncio.run(run())
