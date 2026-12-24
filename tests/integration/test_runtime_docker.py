"""Requires Linux runtime, local prebuilt sandbox image and explicit integration opt-in."""

import asyncio
import io
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.runtime.session_manager import SessionManager

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        os.getenv("AGENTBOX_RUN_DOCKER") != "1",
        reason="Requires AGENTBOX_RUN_DOCKER=1 in Linux runtime with prebuilt sandbox image",
    ),
]


@asynccontextmanager
async def session(warm: bool = False) -> AsyncIterator[tuple[SessionManager, str]]:
    m = SessionManager(
        Settings(
            namespace="test" + uuid4().hex, pool_enabled=warm, pool_target_size=1, pool_max_total=2
        )
    )
    await m.start()
    try:
        if warm:
            async with asyncio.timeout(70):
                while m.pool.warm.empty():
                    await asyncio.sleep(0.1)
        row = await m.create("t")
        assert row["acquire_source"] == ("warm" if warm else "cold")
        yield m, row["session_id"]
    finally:
        await m.shutdown()


async def execute(
    m: SessionManager, sid: str, code: str, timeout_s: float = 10
) -> list[dict[str, Any]]:
    return [ev async for ev in m.stream("t", sid, code, timeout_s)]


@pytest.mark.parametrize("warm", [False, True])
def test_state_and_manual_restart(warm: bool) -> None:
    async def run() -> None:
        async with session(warm) as (m, sid):
            initial = (await m.get("t", sid))["generation"]
            assert (await execute(m, sid, "a=42"))[-1]["status"] == "ok"
            assert (await execute(m, sid, "a*2"))[0]["text"] == "84"
            assert (await m.inspect_vars("t", sid))["a"]["type"] == "int"
            assert (await m.restart("t", sid))["generation"] > initial
            assert (await execute(m, sid, "a"))[-1]["status"] == "error"

    asyncio.run(run())


def test_files_display_and_summary() -> None:
    async def run() -> None:
        async with session() as (m, sid):
            data = b"city,samples\nA,5\nB,10\n"
            await m.upload("t", sid, "data/regions.csv", data)
            assert await m.download("t", sid, "data/regions.csv") == data
            reply = await execute(
                m,
                sid,
                "import pandas as pd\ndf=pd.read_csv('data/regions.csv')\ndf.plot.bar(x='city', y='samples');",
                30,
            )
            assert reply[-1]["status"] == "ok"
            assert (await m.inspect_vars("t", sid))["df"]["shape"] == [2, 2]
            png = next(ev["path"] for ev in reply if ev["type"] == "display")
            assert (await m.download("t", sid, png.removeprefix("/workspace/"))).startswith(
                b"\x89PNG"
            )
            from openpyxl import Workbook

            book = Workbook()
            book.active.append(["city", "n"])
            book.active.append(["杭州", 11])
            excel = io.BytesIO()
            book.save(excel)
            book.close()
            await m.upload("t", sid, "data/cities.xlsx", excel.getvalue())
            assert await m.download("t", sid, "data/cities.xlsx") == excel.getvalue()
            xlsx = await execute(
                m, sid, "print(int(pd.read_excel('data/cities.xlsx')['n'].sum()))", 30
            )
            assert xlsx[-1]["status"] == "ok"
            assert (
                "".join(
                    e["text"] for e in xlsx if e["type"] == "stream" and e["name"] == "stdout"
                ).strip()
                == "11"
            )
            await execute(m, sid, "import os;os.symlink('/tmp','data/link')")
            with pytest.raises(BoxError):
                await m.upload("t", sid, "data/link/file.csv", data)
            clean = await execute(
                m, sid, "assert not [f for f in os.listdir('.') if f.startswith('.transfer_')]"
            )
            assert clean[-1]["status"] == "ok"

    asyncio.run(run())


def test_busy_interrupt_timeout_recovery() -> None:
    async def run() -> None:
        async with session() as (m, sid):
            events = m.stream(
                "t", sid, "import time; print('entered',flush=True); time.sleep(5)", 10
            )
            assert (await anext(events))["type"] == "stream"
            with pytest.raises(BoxError) as conflict:
                await execute(m, sid, "1")
            assert conflict.value.code == "SESSION_BUSY"
            await m.interrupt("t", sid)
            assert [x async for x in events][-1]["status"] == "interrupted"
            assert (await execute(m, sid, "time.sleep(5)", 0.6))[-1]["status"] == "timeout"
            assert (await execute(m, sid, "4+4"))[0]["text"] == "8"

    asyncio.run(run())


@pytest.mark.redis
@pytest.mark.skipif(
    not os.getenv("AGENTBOX_TEST_REDIS_URL"), reason="Requires a dedicated disposable test Redis"
)
def test_adoption_keeps_state_and_removes_orphans() -> None:
    async def run() -> None:
        import redis.asyncio as redis

        r = redis.from_url(os.environ["AGENTBOX_TEST_REDIS_URL"])
        cfg = Settings(namespace="test" + uuid4().hex, pool_enabled=False)
        m = SessionManager(cfg, r)
        await m.start()
        try:
            sid = (await m.create("t"))["session_id"]
            assert (await execute(m, sid, "sentinel=13"))[-1]["status"] == "ok"
            orphan = await m.docker.create()
            orphan.bridge.close()
            await m.shutdown()
            m = SessionManager(cfg, r)
            await m.start()
            assert (await execute(m, sid, "sentinel"))[0]["text"] == "13"
            assert len(await asyncio.to_thread(m.docker.list_owned)) == 1
            await m.close("t", sid)
        finally:
            await m.shutdown()
            await r.aclose()

    asyncio.run(run())
