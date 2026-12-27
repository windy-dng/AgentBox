"""Opt-in local Docker and Redis with scripted replies and real IPython / ASGI / SSE."""

from __future__ import annotations

import asyncio
import io
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest

from agentbox.agent.codeact import CodeAct
from agentbox.agent.llm_client import ScriptedLLM, scripted_call
from agentbox.api.app import create_app, tenant_for
from agentbox.config import Settings
from agentbox.queue import worker
from agentbox.queue.streams import TaskQueue
from agentbox.runtime.session_manager import SessionManager
from agentbox.sdk import AsyncAgentBox

pytestmark = [
    pytest.mark.redis,
    pytest.mark.docker,
    pytest.mark.skipif(
        os.getenv("AGENTBOX_RUN_DOCKER") != "1" or not os.getenv("AGENTBOX_TEST_REDIS_URL"),
        reason="Needs two disposable local services",
    ),
]

DATA = (Path(__file__).resolve().parents[2] / "examples/sales.csv").read_bytes()
PAYLOAD = {
    "question": "按地区汇总销售额，给出前两名及差额",
    "files": ["sales.csv"],
    "group_sum_check": {"group_by": "region", "value": "amount"},
}
CALC = """import pandas as pd
frame = pd.read_csv('/workspace/data/sales.csv')
totals = frame.groupby('region')['amount'].sum().sort_values(ascending=False)
gap = totals.iloc[0] - totals.iloc[1]
print(f'@region[{totals.index[0]}] @first[{totals.iloc[0]}] @second[{totals.iloc[1]}] @gap[{gap}]')
"""
CORRECT = "@region[East] @first[52] @second[43] @gap[9]"
WRONG = CORRECT.replace("[9]", "[10]")


@asynccontextmanager
async def stack(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    dataset: tuple[str, bytes] = ("sales.csv", DATA),
) -> AsyncIterator[tuple[TaskQueue, AsyncAgentBox, SessionManager]]:
    from redis.asyncio import Redis

    url = os.environ["AGENTBOX_TEST_REDIS_URL"]
    assert urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
    db = Redis.from_url(url, decode_responses=True)
    cfg = Settings(
        data_dir=folder,
        namespace="evidence_" + uuid4().hex,
        agent_mode=mode,
        scripted=True,
        pool_enabled=False,
        claim_idle_ms=300,
    )
    manager = SessionManager(cfg)
    try:
        await manager.start()
        queue = TaskQueue(cfg, db)
        await queue.start()
        app = create_app(cfg, manager=manager, queue=queue)
        app.dependency_overrides[tenant_for] = lambda: "local"

        def connect(*args: object) -> AsyncAgentBox:
            return AsyncAgentBox(transport=httpx.ASGITransport(app=app))

        monkeypatch.setattr(worker, "make_client", connect)
        async with connect() as sdk:
            await sdk.upload_dataset(*dataset)
            yield queue, sdk, manager
    finally:
        await manager.shutdown()
        await db.aclose()


@pytest.mark.parametrize(
    "mode,problem,repair",
    [
        ("codeblock", "evidence_mismatch", True),
        ("tools", "group_sum_mismatch", True),
        ("codeblock", "group_sum_mismatch", False),
    ],
)
def test_answer_correction_through_queue_and_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, problem: str, repair: bool
) -> None:
    def cell(source: str, name: str):
        return scripted_call(source, name) if mode == "tools" else f"```python\n{source}```"

    prefix = "" if mode == "tools" else "FINAL ANSWER: "
    arithmetic = problem == "group_sum_mismatch"
    first = CALC.replace("gap = totals", "gap = 1 + totals") if arithmetic else CALC
    replies = [cell(first, "first"), prefix + WRONG]
    if repair and arithmetic:
        replies.append(cell(CALC, "again"))
    replies.append(prefix + (CORRECT if repair else WRONG))
    llm = ScriptedLLM(replies)
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run() -> None:
        async with stack(tmp_path, monkeypatch, mode) as (queue, sdk, manager):
            task = await sdk.submit_task(PAYLOAD, idempotency_key="one")
            tid = task["task_id"]
            ticket = await queue.receive("worker", block_ms=0)
            assert ticket and ticket.tid == tid
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(tid))["result"]
            events = [event async for event in sdk.stream_task_events(tid)]
            retries = [e for e in events if e["event"] == "evidence_correction"]
            assert len(retries) == 1 and retries[0]["data"]["reason"] == problem
            assert result["trace"][1]["status"] == problem
            assert result["evidence_corrections"] == 1 and result["scripted"]
            assert result["group_sum_check"] == {"groups": 2, "rows": 4}
            assert events[-1]["event"] == "done" and not manager.slots
            assert not await queue.load(ticket)
            resumed = [e async for e in sdk.stream_task_events(tid, events[-2]["id"])]
            assert resumed == events[-1:]
            final = resumed[0]["data"]
            assert final["verification"] == result["verification"]
            assert final["evidence_step"] == result["evidence_step"]
            assert final["group_sum_check"] == result["group_sum_check"]
            if repair:
                assert result["answer"] == CORRECT and result["status"] == "succeeded"
                assert result["verification"] == "group_sum_matched"
                assert result["evidence_step"] == (3 if arithmetic else 1)
                assert events[-2]["event"] == "answer"
            else:
                assert result["error"] == problem and result["status"] == "failed"
                assert not final["answer"] and not any(e["event"] == "answer" for e in events)

    asyncio.run(run())


def test_excel_reprints_required_fields_using_live_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from openpyxl import Workbook

    book = Workbook()
    for row in (["region", "amount"], ["East", 20], ["West", 18], ["East", 32], ["West", 25]):
        book.active.append(row)
    workbook = io.BytesIO()
    book.save(workbook)
    book.close()
    code = (
        "import pandas as pd\n"
        "df = pd.read_excel('/workspace/data/sales.xlsx')\n"
        "sums = df.groupby('region')['amount'].sum().sort_values(ascending=False)\n"
        "gap = sums.iloc[0] - sums.iloc[1]\nprint(gap)"
    )
    llm = ScriptedLLM(
        [
            scripted_call(code, "compute"),
            "@gap[9]",
            scripted_call("print(f'@gap[{gap}]')", "reprint"),
            "@gap[9]",
        ]
    )
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run() -> None:
        async with stack(tmp_path, monkeypatch, "tools", ("sales.xlsx", workbook.getvalue())) as (
            queue,
            sdk,
            manager,
        ):
            task = await sdk.submit_task(
                {
                    "files": ["sales.xlsx"],
                    "question": "按地区汇总后前两名相差多少？",
                    "format": "@gap[差额]",
                    "require_evidence": True,
                }
            )
            ticket = await queue.receive("excel", block_ms=0)
            assert ticket and ticket.tid == task["task_id"]
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(ticket.tid))["result"]
            assert result["answer"] == "@gap[9]" and result["execution_errors"] == 0
            assert result["trace"][1]["status"] == "evidence_missing"
            assert result["verification"] == "execution_matched"
            assert result["evidence_step"] == 3 and result["evidence_corrections"] == 1
            assert "group_sum_check" not in result and not manager.slots
            events = [e async for e in sdk.stream_task_events(ticket.tid)]
            assert events[-1]["event"] == "done"
            assert events[-1]["data"]["verification"] == result["verification"]
            assert sum(e["event"] == "evidence_correction" for e in events) == 1
            assert not await queue.load(ticket)

    asyncio.run(run())


def test_column_whitespace_observed_and_repaired_through_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repaired = CALC.replace("['amount']", "['amount ']")
    llm = ScriptedLLM([scripted_call(CALC, "wrong"), scripted_call(repaired, "fix"), CORRECT])
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run() -> None:
        sample = ("sales.csv", DATA.replace(b"month,amount", b"month,amount ", 1))
        async with stack(tmp_path, monkeypatch, "tools", sample) as (queue, sdk, manager):
            task = await sdk.submit_task(
                {
                    **PAYLOAD,
                    "column_hints": True,
                    "group_sum_check": {"group_by": "region", "value": "amount "},
                }
            )
            ticket = await queue.receive("headers", block_ms=0)
            assert ticket and ticket.tid == task["task_id"]
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(ticket.tid))["result"]
            assert result["verification"] == "group_sum_matched"
            assert result["execution_errors"] == 1 and result["column_hint_count"] == 1
            assert result["trace"][0]["column_hint"] == "whitespace"
            assert result["answer"] == CORRECT and result["evidence_step"] == 2
            feedback = llm.calls[1]["messages"][-1]["content"]
            assert "[Column lookup]" in feedback and "KeyError" in feedback
            assert "@gap[9]" not in feedback
            events = [e async for e in sdk.stream_task_events(ticket.tid)]
            notes = [e["data"].get("column_hint") for e in events if e["event"] == "observation"]
            assert notes == ["whitespace", None]
            assert events[-1]["data"]["column_hint_count"] == 1
            assert not manager.slots and not await queue.load(ticket)

    asyncio.run(run())


def test_tied_winners_stop_before_inference_and_release_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedLLM([])
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run() -> None:
        tied = ("sales.csv", b"region,amount\nEast,5\nWest,5\n")
        async with stack(tmp_path, monkeypatch, "codeblock", tied) as (queue, sdk, manager):
            task = await sdk.submit_task(PAYLOAD)
            ticket = await queue.receive("tie", block_ms=0)
            assert ticket and ticket.tid == task["task_id"]
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(ticket.tid))["result"]
            assert result["status"] == "failed" and result["error"] == "INVALID_GROUP_INPUT"
            assert not llm.calls and not manager.slots
            assert not await queue.load(ticket)
            events = [e async for e in sdk.stream_task_events(ticket.tid)]
            assert events[-1]["event"] == "done"
            assert events[-1]["data"]["error"] == "INVALID_GROUP_INPUT"
            assert not any(e["event"] in ("step", "code", "answer") for e in events)

    asyncio.run(run())


@pytest.mark.parametrize("vary", [False, True])
def test_worker_takeover_replays_visible_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vary: bool
) -> None:
    async def run() -> None:
        async with stack(tmp_path, monkeypatch, "tools") as (queue, sdk, manager):
            task = await sdk.submit_task(PAYLOAD)
            identifier = task["task_id"]
            old = await queue.receive("one", block_ms=0)
            assert old and old.tid == identifier
            guard = await worker.restore(queue, old, sdk, {"sales.csv": DATA})
            code = "from uuid import uuid4\nprint(uuid4().hex)" if vary else CALC
            first = ScriptedLLM([scripted_call(code)])
            with pytest.raises(RuntimeError, match="no responses left"):
                await CodeAct(queue.settings, first).run(
                    guard, old.task["payload"], checkpoint=guard.save, inputs={"sales.csv": DATA}
                )
            committed = await queue.load(old)
            assert committed and not committed.dirty
            assert len(committed.state["replay_digests"]) == 2
            # Simulate losing an ACK after the next mutation. This sandbox is test-owned.
            await guard.execute("extra = 1")
            dirty = await queue.load(old)
            assert dirty and dirty.dirty
            await sdk.close_session()
            await asyncio.sleep(0.4)
            new = await queue.receive("two", block_ms=0)
            assert new and new.tid == identifier and new.attempt == 2
            retry = ScriptedLLM([CORRECT])
            monkeypatch.setattr(worker, "make_llm", lambda *args: retry)
            await worker.run_delivery(queue, new)
            result = (await sdk.get_task(identifier))["result"]
            events = [e["event"] async for e in sdk.stream_task_events(identifier)]
            assert events.count("done") == 1 and not manager.slots
            assert not await queue.load(new)
            if vary:
                assert result["error"] == "REPLAY_DIVERGED" and not retry.calls
                assert "answer" not in events and "replayed" not in events
            else:
                assert result["answer"] == CORRECT and result["verification"] == "group_sum_matched"
                assert result["evidence_step"] == 1 and len(retry.calls) == 1
                assert events.count("replayed") == 1

    asyncio.run(run())


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_column_keys_and_pre_execution_guard_with_real_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """A partially executed cell must not divide the same numbers twice."""
    name = "units." + suffix
    blob = b"region,value \nA,150\nB,230\n"
    reader = "read_csv"
    select = "col=column_keys(df,'value')"
    retry_key = "column_keys(df, 'value')"
    if suffix == "xlsx":
        from openpyxl import Workbook

        data = io.BytesIO()
        book = Workbook()
        for row in (["region", "value "], ["A", 150], ["B", 230]):
            book.active.append(row)
        book.save(data)
        book.close()
        blob, reader = data.getvalue(), "read_excel"
        # The same padded label, referenced first via unpacking and then literally.
        select = "by,col=column_keys(df,['region','value'])"
        retry_key = "'value '"

    first = (
        f"import pandas as pd\ndf=pd.{reader}('/workspace/data/{name}')\n"
        f"{select}\ndf[col] //= 10\nraise ValueError('after conversion')"
    )
    duplicate = f"df[{retry_key}] //= 10\nprint('must not run')"
    recover = (
        "selected=column_keys(df, [' value', 'region'])\n"
        "assert df[selected].iloc[:,0].tolist()==[15,23]\n"
        "print(f'@total[{df[selected[0]].sum()}]')"
    )
    llm = ScriptedLLM(
        [f"```python\n{code}\n```" for code in [first, duplicate, recover]]
        + ["FINAL ANSWER: @total[38]"]
    )
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run():
        async with stack(tmp_path, monkeypatch, "codeblock", (name, blob)) as (queue, sdk, manager):
            task = await sdk.submit_task(
                {"question": "Sum after scaling", "files": [name], "format": "@total[n]"}
            )
            delivery = await queue.receive("one", block_ms=0)
            assert delivery and delivery.tid == task["task_id"]
            await worker.run_delivery(queue, delivery)
            result = (await sdk.get_task(delivery.tid))["result"]
            assert (
                result["answer"] == "@total[38]" and result["verification"] == "execution_matched"
            )
            assert (
                result["steps"] == 4
                and result["execution_errors"] == 1
                and result["evidence_step"] == 3
            )
            assert (
                result["trace"][1]["status"] == "retry_blocked"
                and "observation" not in result["trace"][1]
            )
            events = [e async for e in sdk.stream_task_events(delivery.tid)]
            assert [e["data"]["step"] for e in events if e["event"] == "code"] == [1, 3]
            assert [e["data"]["step"] for e in events if e["event"] == "observation"] == [1, 3]
            blocked = [e for e in events if e["event"] == "retry_blocked"]
            assert len(blocked) == 1 and blocked[0]["data"]["flags"][0]["failed_step"] == 1
            assert "value" not in str(blocked[0]["data"])
            assert next(e for e in events if e["event"] == "preview")["data"]["column_helper_ready"]
            resumed = [e async for e in sdk.stream_task_events(delivery.tid, events[-2]["id"])]
            assert resumed == events[-1:] and resumed[0]["event"] == "done"
            final = resumed[0]["data"]
            assert (
                final["retry_guard"]
                and final["retry_block_count"] == 1
                and final["column_helper_ready"]
            )
            assert not manager.slots and await queue.load(delivery) is None

    asyncio.run(run())


def test_replay_after_partial_failure_restores_helper_and_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliberately lose the first kernel. Rebuild committed cells under another Worker."""
    blob = b"n \n150\n230\n"
    first = (
        "import pandas as pd\ndf=pd.read_csv('/workspace/data/n.csv')\n"
        "df[column_keys(df,'n')] //= 10\nraise ValueError('after write')"
    )
    duplicate = "df[column_keys(df,'n')] //= 10\nprint('must not run')"
    final = "values=df[column_keys(df, 'n')]\nassert values.tolist()==[15,23]\nprint(f'@total[{values.sum()}]')"

    async def run():
        async with stack(tmp_path, monkeypatch, "tools", ("n.csv", blob)) as (queue, sdk, manager):
            job = await sdk.submit_task(
                {"question": "sum", "files": ["n.csv"], "format": "@total[value]"}
            )
            old = await queue.receive("first", block_ms=0)
            assert old and old.tid == job["task_id"]
            guard = await worker.restore(queue, old, sdk, {"n.csv": blob})
            model = ScriptedLLM([scripted_call(first, "init")])
            with pytest.raises(RuntimeError, match="no responses left"):
                await CodeAct(queue.settings, model).run(
                    guard,
                    old.task["payload"],
                    checkpoint=guard.save,
                    emit=lambda k, d: queue.emit(old, k, d),
                )
            saved = await queue.load(old)
            assert saved and saved.state["retry_watch"] and saved.state["column_helper_ready"]
            assert saved.state["code_statuses"] == ["ok", "error"]
            await guard.execute("df = None")
            await sdk.close_session()
            await asyncio.sleep(0.4)
            second = await queue.receive("takeover", block_ms=0)
            assert second and second.attempt == 2 and second.tid == old.tid
            llm = ScriptedLLM(
                [scripted_call(duplicate, "unsafe"), scripted_call(final, "repair"), "@total[38]"]
            )
            monkeypatch.setattr(worker, "make_llm", lambda *args: llm)
            await worker.run_delivery(queue, second)
            result = (await sdk.get_task(old.tid))["result"]
            assert result["answer"] == "@total[38]" and result["retry_block_count"] == 1
            assert result["column_helper_ready"] and result["evidence_step"] == 3
            events = [e async for e in sdk.stream_task_events(old.tid)]
            assert [e["data"]["steps"] for e in events if e["event"] == "replayed"] == [2]
            assert [e["data"]["step"] for e in events if e["event"] == "retry_blocked"] == [2]
            assert sum(e["event"] == "done" for e in events) == 1
            assert await queue.load(second) is None and not manager.slots

    asyncio.run(run())


def test_ambiguous_keys_are_not_resolved_to_the_first_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "import pandas as pd\ndf=pd.read_csv('/workspace/data/n.csv')\nprint(df[column_keys(df,'n')].sum())"
    llm = ScriptedLLM([scripted_call(code)])
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run():
        async with stack(tmp_path, monkeypatch, "tools", ("n.csv", b"n ,n\n1,2\n")) as (
            queue,
            sdk,
            manager,
        ):
            job = await sdk.submit_task({"question": "sum", "files": ["n.csv"], "max_steps": 1})
            ticket = await queue.receive("names", block_ms=0)
            assert ticket and ticket.tid == job["task_id"]
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(ticket.tid))["result"]
            assert result["status"] == "failed" and not result["answer"]
            assert (
                result["execution_errors"] == 1
                and "Ambiguous column" in result["trace"][0]["observation"]
            )
            assert not manager.slots

    asyncio.run(run())


def test_raw_duplicate_headers_fail_before_the_first_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = ScriptedLLM([])
    monkeypatch.setattr(worker, "make_llm", lambda *args: llm)

    async def run():
        async with stack(tmp_path, monkeypatch, "tools", ("n.csv", b"n,n\n1,2\n")) as (
            queue,
            sdk,
            manager,
        ):
            job = await sdk.submit_task({"question": "sum", "files": ["n.csv"]})
            ticket = await queue.receive("names", block_ms=0)
            assert ticket and ticket.tid == job["task_id"]
            await worker.run_delivery(queue, ticket)
            result = (await sdk.get_task(ticket.tid))["result"]
            assert result["error"] == "duplicate_headers" and not result["column_helper_ready"]
            assert not llm.calls and not manager.slots
            events = [e async for e in sdk.stream_task_events(ticket.tid)]
            assert events[-1]["data"]["error"] == "duplicate_headers"
            assert not any(e["event"] in {"step", "code", "answer"} for e in events)

    asyncio.run(run())
