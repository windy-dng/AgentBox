"""Pure state-machine tests. These do not claim Redis or container coverage."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.queue.admission import consume
from agentbox.queue.checkpoint import Checkpoint, file_names, manifest
from agentbox.queue.idempotency import canonical, digest, existing_task, request_key
from agentbox.queue.streams import Delivery, TaskQueue, valid_event_id
from agentbox.queue.worker import read_datasets, restore


def test_bucket_depleted_refills_fractionally_and_rejects_reversed_clock() -> None:
    state = consume({}, 10, 2, 2)
    for now in [10]:
        state = consume(state, now, 2, 2)
    for now in [8, 10, 10.4]:
        with pytest.raises(BoxError) as error:
            consume(state, now, 2, 2)
        assert error.value.status == 429 and error.value.code == "RATE_LIMITED"
    assert consume(state, 10.5, 2, 2)["tokens"] == 0
    assert consume(state, 11.5, 2, 2)["tokens"] == 1


def test_request_identity_and_conflict() -> None:
    assert request_key("abc", "x") != request_key("xyz", "x")
    assert digest({"b": 1, "a": 2}) == digest({"a": 2, "b": 1})
    original = canonical({"task_id": "abc", "fingerprint": digest([1, 2])})
    assert existing_task(original, digest([1, 2])) == "abc"
    with pytest.raises(BoxError) as mismatch:
        existing_task(original, digest([2, 1]))
    assert mismatch.value.status == 409
    for key in ["", "abc\n", " " * 3, "x" * 257]:
        with pytest.raises(BoxError):
            request_key("tenant", key)


def test_event_id_validation() -> None:
    assert valid_event_id("") == "0-0"
    assert valid_event_id("123-2") == "123-2"
    for item in ["$", "-1", "11:3", "bad", str(2**64)]:
        with pytest.raises(BoxError):
            valid_event_id(item)


@pytest.mark.parametrize(
    "paths",
    [
        ["../other/in.csv"],
        ["a/../in.csv"],
        ["a.xlsx", "x/a.XLSX"],
        ["x.xls"],
        ["C:/a.csv"],
        ["/etc/x.csv"],
        ["x\\a.csv"],
        ["bad\x00.csv"],
        ["folder./a.csv"],
        ["a//b.csv"],
        ["a.csv "],
        ["a.csv\n"],
        ["bad|a.csv"],
        ["../in.csv"],
        ["a.py"],
    ],
)
def test_restricted_inputs(paths: list[str]) -> None:
    with pytest.raises(BoxError):
        file_names(paths)


def test_tenant_and_input_manifest(tmp_path: Path) -> None:
    a, b = tmp_path / "one", tmp_path / "two"
    a.mkdir()
    b.mkdir()
    (a / "数据.csv").write_bytes(b"x\n1\n")
    (b / "数据.csv").write_bytes(b"x\n2\n")
    by_a = read_datasets(tmp_path, "one", ["数据.csv"], 4)
    by_b = read_datasets(tmp_path, "two", ["数据.csv"], 4)
    assert by_a["数据.csv"] == b"x\n1\n" and manifest(by_a) != manifest(by_b)
    with pytest.raises(BoxError):
        read_datasets(tmp_path, "one", ["数据.csv"], 3)
    with pytest.raises(BoxError):
        read_datasets(tmp_path, "one", ["../two/数据.csv"], 100)
    with pytest.raises(BoxError):
        read_datasets(tmp_path, "../two", ["数据.csv"], 100)


def test_checkpoint_roundtrip() -> None:
    value = Checkpoint(
        session_id="s",
        generation=2,
        state={"steps": 4, "messages": [{"role": "tool", "content": "a\nb"}]},
    )
    assert Checkpoint.model_validate_json(value.encode()) == value
    with pytest.raises(ValidationError):
        Checkpoint.model_validate_json(json.dumps({"state": {}}))


class Recorder:
    """Recording SDK boundary; never executes Python."""

    def __init__(self, gen: int = 1, missing: bool = False):
        self.session_id = ""
        self.generation = gen
        self.missing = missing
        self.calls = []

    async def attach(self, sid: str) -> None:
        if self.missing:
            raise BoxError("NOT_FOUND", "gone", 404)
        self.session_id = sid

    async def close_session(self) -> None:
        self.session_id = ""

    async def create_session(self) -> None:
        assert not self.session_id
        self.generation = 1
        self.session_id = "new"

    async def upload(self, path: str, data: bytes) -> None:
        self.calls.append(("upload", path))

    async def execute(self, code: str, timeout_s: float | None = None) -> dict:
        self.calls.append(("cell", code))
        return {"status": "ok"}


class MemoryLog:
    def __init__(self, cp: Checkpoint):
        self.saved = [cp.encode()]

    async def save(self, d: Delivery, state: Checkpoint) -> None:
        self.saved.append(state.encode())

    async def load(self, d: Delivery) -> Checkpoint:
        return Checkpoint.model_validate_json(self.saved[-1])

    async def emit(self, d: Delivery, kind: str, event: dict) -> None:
        assert kind == "replayed"


@pytest.mark.parametrize(
    "dirty,gen,missing,expected",
    [
        (False, 1, False, "old"),
        (True, 1, False, "new"),
        (False, 2, False, "new"),
        (False, 1, True, "new"),
    ],
)
def test_restore_and_exec_fence(dirty: bool, gen: int, missing: bool, expected: str) -> None:
    async def run() -> None:
        files = {"data.csv": b"column\nvalue\n"}
        cp = Checkpoint(
            state={"codes": ["first"], "code_statuses": ["ok"]},
            session_id="old",
            generation=1,
            files=manifest(files),
            dirty=dirty,
        )
        q = MemoryLog(cp)
        d = Delivery("task", "stream", "0", "consumer", 2, {})
        client = Recorder(gen, missing)
        session = await restore(q, d, client, files)
        assert session.session_id == expected
        assert client.calls == (
            [] if expected == "old" else [("upload", "data/data.csv"), ("cell", "first")]
        )
        assert not (await q.load(d)).dirty
        await session.execute("second")
        assert (await q.load(d)).dirty
        await session.save({"steps": 2})
        assert not (await q.load(d)).dirty
        with pytest.raises(BoxError) as changed:
            await restore(q, d, client, {"data.csv": b"different"})
        assert changed.value.code == "INPUT_CHANGED"

    asyncio.run(run())


@pytest.mark.parametrize(
    "change", ["none", "same_status_different_output", "missing_digest", "old_version"]
)
def test_replay_checks_execution_output_before_resuming(change: str) -> None:
    from agentbox.agent.execution_evidence import replay_digest
    from agentbox.agent.prompts import PROMPT_VERSION

    async def run() -> None:
        recorded = {"status": "ok"}
        if change == "same_status_different_output":
            recorded["stdout"] = "@gap[9]"
        state = {
            "prompt_version": "earlier-version" if change == "old_version" else PROMPT_VERSION,
            "codes": ["first"],
            "code_statuses": ["ok"],
            "replay_digests": [] if change == "missing_digest" else [replay_digest(recorded)],
        }
        cp = Checkpoint(state=state, session_id="old", generation=1, dirty=True)
        q = MemoryLog(cp)
        d = Delivery("task", "stream", "0", "consumer", 2, {})
        client = Recorder()
        if change == "none":
            session = await restore(q, d, client, {})
            assert session.session_id == "new" and not (await q.load(d)).dirty
        else:
            with pytest.raises(BoxError) as exc:
                await restore(q, d, client, {})
            assert (
                exc.value.code
                == {
                    "same_status_different_output": "REPLAY_DIVERGED",
                    "missing_digest": "CHECKPOINT_INVALID",
                    "old_version": "CHECKPOINT_INCOMPATIBLE",
                }[change]
            )
            assert (await q.load(d)).dirty
            if change in ("missing_digest", "old_version"):
                assert not client.calls

    asyncio.run(run())


async def simulated_queue(redis: Any) -> None:
    cfg = Settings(
        namespace="unit", rate_limit_burst=1, rate_limit_rps=0.001, admission_enabled=True
    )
    q = TaskQueue(cfg, redis)
    await q.start()
    body = {"payload": {"question": "count rows"}}
    first = await q.submit("a", body, "abc")
    again = await q.submit("a", body, "abc")
    assert first["task_id"] == again["task_id"] and again["deduplicated"]
    with pytest.raises(BoxError) as rate:
        await q.submit("a", body)
    assert rate.value.code == "RATE_LIMITED"
    with pytest.raises(BoxError) as mismatch:
        await q.submit("a", {"payload": {"question": "count nulls"}}, "abc")
    assert mismatch.value.status == 409
    other = await q.submit("b", body, "abc")
    assert first["task_id"] != other["task_id"]
    with pytest.raises(BoxError) as tenant:
        await q.get("a", other["task_id"])
    assert tenant.value.status == 404
    await redis.aclose()


def test_fakeredis_admission() -> None:
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    asyncio.run(simulated_queue(fakeredis.FakeRedis(decode_responses=True)))
