"""Offline API tests. Exercise the real ASGI routes, SDK, file parser and queue.
No Docker or external service is contacted. The only simulated boundaries are explicit.
"""

import asyncio
import io
import runpy
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentbox.agent.prompts import _agentbox_preview
from agentbox.api.app import create_app, tenant_for
from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.eval.ablation import matrix
from agentbox.eval.scorer import score, summary
from agentbox.eval.splits import freeze
from agentbox.queue.streams import TaskQueue
from agentbox.queue.worker import read_datasets
from agentbox.sdk.client import AsyncAgentBox


class FixtureManager:
    async def create(self, tenant: str, *args: Any) -> dict:
        return {"session_id": "demonstration", "status": "ready", "generation": 1}

    async def close(self, *args: Any) -> None:
        pass

    async def stream(self, tenant: str, sid: str, code: str, timeout: float):
        if code == "busy":
            raise BoxError("SESSION_BUSY", "locked", 409)
        yield {"id": "1", "type": "stream", "name": "stdout", "text": "中文\nsecond"}
        yield {
            "id": "1",
            "type": "display",
            "mime": "image/png",
            "path": "/workspace/outputs/chart.png",
        }
        yield {"id": "1", "type": "result", "text": "42"}
        yield {
            "id": "1",
            "type": "done",
            "status": "ok",
            "generation": 1,
            "duration_ms": 1,
            "execution_count": 1,
            "truncated": False,
        }


def test_http_sse_and_errors() -> None:
    async def run() -> None:
        app = create_app(Settings(), manager=FixtureManager())
        t = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(base_url="http://test", transport=t) as c:
            assert (await c.get("/healthz")).status_code == 200
            assert (await c.get("/readyz")).status_code == 503
            denied = await c.post("/v1/sessions", json={})
            assert denied.status_code == 401 and denied.json()["error"]["code"] == "UNAUTHORIZED"
        app.dependency_overrides[tenant_for] = lambda: "example"
        async with AsyncAgentBox(transport=t) as sdk:
            await sdk.create_session()
            r = await sdk.execute("fixture")
            assert (
                r["stdout"] == "中文\nsecond"
                and r["result"] == "42"
                and r["outputs"][0]["type"] == "image/png"
            )
            events = [x async for x in await sdk.execute("fixture", stream=True)]
            assert [e["type"] for e in events] == ["stream", "display", "result", "done"]
            assert events[0]["text"] == "中文\nsecond"
            with pytest.raises(BoxError) as err:
                await sdk.execute("busy", stream=True)
            assert err.value.status == 409
            with pytest.raises(BoxError):
                await sdk.execute("fixture", timeout_s=1e6)
            with pytest.raises(BoxError):
                await sdk.download("../a")

    asyncio.run(run())


def test_fake_recovery() -> None:
    db = pytest.importorskip("fakeredis.aioredis")
    exercise = runpy.run_path(str(Path(__file__).parents[1] / "integration/test_queue_redis.py"))[
        "exercise"
    ]
    asyncio.run(exercise(db.FakeRedis(decode_responses=True)))


def test_upload_queue_replay(tmp_path: Path, capsys: Any) -> None:
    db = pytest.importorskip("fakeredis.aioredis").FakeRedis(decode_responses=True)
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["city", "n"])
    book.active.append(["Tokyo", 4])
    out = io.BytesIO()
    book.save(out)

    async def run() -> None:
        cfg = Settings(data_dir=tmp_path)
        queue = TaskQueue(cfg, db)
        await queue.start()
        app = create_app(cfg, manager=FixtureManager(), queue=queue)
        app.dependency_overrides[tenant_for] = lambda: "local"
        async with AsyncAgentBox(transport=httpx.ASGITransport(app=app)) as sdk:
            data = {"table.csv": b"city,n\nParis,3\n", "sample.xlsx": out.getvalue()}
            for name, content in data.items():
                assert (await sdk.upload_dataset(name, content))["size"] == len(content)
            assert read_datasets(tmp_path, "local", list(data), cfg.max_file_bytes) == data
            _agentbox_preview(list(data), str(tmp_path / "local") + "/")
            preview = capsys.readouterr().out
            assert "Tokyo" in preview and "Paris" in preview
            for path in ("../escape.csv", "a.xlsm", "nested/data.csv", "book.xlsx", "table.csv"):
                with pytest.raises(BoxError):
                    await sdk.upload_dataset(path, b"bad")
            payload = {"question": "count", "files": list(data)}
            job = await sdk.submit_task(payload, idempotency_key="request-1")
            assert (await sdk.submit_task(payload, idempotency_key="request-1"))["deduplicated"]
            tid = job["task_id"]
            delivery = await queue.receive("worker", block_ms=0)
            assert delivery and delivery.tid == tid
            await queue.finish(delivery, {"status": "succeeded", "answer": "demo"})
            events = [v async for v in sdk.stream_task_events(tid)]
            assert [e["event"] for e in events] == ["queued", "running", "done"]
            assert [v async for v in sdk.stream_task_events(tid, events[1]["id"])] == events[-1:]
            assert (await sdk.get_task(tid))["result"]["answer"] == "demo"
            app.dependency_overrides[tenant_for] = lambda: "other"
            with pytest.raises(BoxError) as err:
                await sdk.get_task(tid)
            assert err.value.status == 404
        await db.aclose()

    asyncio.run(run())


def test_partial_and_missing_answers() -> None:
    ans = [["amount", "4.0000001"], ["group", "west"]]
    assert score("@amount[4] @group[east]", ans)["sub_correct"] == 1
    assert score("", ans)["sub_correct"] == 0
    assert score("@amount[4] @group[west]", ans)["correct"]
    assert not score("@amount[4.001] @group[west]", ans)["correct"]
    assert score("@x[]", [["x", ""]])["correct"]
    assert not score("", [["x", ""]])["correct"]
    assert not score("@x[6] @x[7]", [["x", "6"]])["correct"]


def test_frozen_split(tmp_path: Path) -> None:
    ids = list(range(60))
    s = freeze(tmp_path, ids, "stable")
    assert len(s["tune"]) == 50 and len(s["test"]) == 10 and not set(s["tune"]) & set(s["test"])
    assert freeze(tmp_path, ids[::-1], "stable") == s
    with pytest.raises(ValueError):
        freeze(tmp_path, ids, "modified")
    assert len(matrix(Path("docs/ablation.yml"))) == 6


def test_no_synthetic_usage_or_recovery_rate() -> None:
    rec = dict(
        id=1,
        correct=False,
        execution_errors=0,
        usage_complete=False,
        steps=1,
        elapsed=2,
        sub_total=1,
        sub_correct=0,
        format_corrections=0,
        timeouts=0,
        kernel_restarts=0,
        error="max_steps",
        status="failed",
    )
    stats = summary([rec])
    assert stats["mean_tokens"]["prompt_tokens"] is None and stats["recovery"] is None
    assert stats["max_steps_rate"] == 1 and stats["abq"] == 0
