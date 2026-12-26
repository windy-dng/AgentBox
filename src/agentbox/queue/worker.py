"""Agent worker. Redis and SDK dependencies are loaded only at worker startup."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from agentbox.agent.execution_evidence import replay_digest
from agentbox.agent.prompts import PROMPT_VERSION
from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.logging import event

from .checkpoint import Checkpoint, load_inputs, manifest
from .streams import Delivery, LostLease, TaskQueue


def read_datasets(root: Path, tenant: str, files: list[str], limit: int) -> dict[str, bytes]:
    if not files:
        return {}
    base = Path(root).resolve()
    directory = base / tenant
    if directory.is_symlink() or directory.resolve().parent != base or directory.name != tenant:
        raise BoxError("INVALID_PATH", "Invalid tenant directory")
    try:
        return load_inputs(directory, files, limit)
    except OSError as exc:
        raise BoxError("INVALID_PATH", "Cannot read input file") from exc


def make_client(settings: Settings, task: dict[str, Any]) -> Any:
    from agentbox.sdk.client import AsyncAgentBox

    key = next((k for k, t in settings.api_keys.items() if t == task["tenant"]), None)
    if not key:
        raise BoxError("UNAUTHORIZED", "Tenant disabled", 403)
    return AsyncAgentBox(settings.runtime_url, key)


def make_llm(settings: Settings, payload: dict[str, Any], state: dict[str, Any]) -> Any:
    from agentbox.agent.llm_client import OpenAICompatClient, ScriptedLLM, scripted_call

    if settings.scripted:
        # Only selectable by the worker operator. Never consume a script sent
        # by a task, nor count scripted answers in inference benchmarks.
        code = "print(6*7)"
        if settings.agent_mode == "tools":
            replies = [scripted_call(code), "@answer[42]"]
        else:
            replies = [
                "\x60\x60\x60python\n" + code + "\n\x60\x60\x60",
                "FINAL ANSWER: @answer[42]",
            ]
        return ScriptedLLM(replies[state.get("steps", 0) :])
    return OpenAICompatClient(settings, payload.get("model"))


class GuardedSession:
    """Fence each model-generated mutation against stale ownership."""

    def __init__(self, client: Any, queue: TaskQueue, delivery: Delivery, checkpoint: Checkpoint):
        self.client = client
        self.queue = queue
        self.delivery = delivery
        self.checkpoint = checkpoint

    @property
    def session_id(self) -> str:
        return self.client.session_id

    @property
    def generation(self) -> int:
        return self.client.generation

    async def save(self, state: dict[str, Any]) -> None:
        self.checkpoint.state = state
        self.checkpoint.generation = self.generation
        self.checkpoint.dirty = False
        await self.queue.save(self.delivery, self.checkpoint)

    async def execute(self, code: str, timeout_s: float | None = None) -> dict[str, Any]:
        self.checkpoint.dirty = True
        await self.queue.save(self.delivery, self.checkpoint)
        return await self.client.execute(code, timeout_s=timeout_s)

    async def inspect_vars(self) -> dict[str, Any]:
        return await self.client.inspect_vars()


async def restore(
    queue: TaskQueue, d: Delivery, client: Any, inputs: dict[str, bytes]
) -> GuardedSession:
    """Resume only a clean matching generation, otherwise replay committed cells."""
    sig = manifest(inputs)
    prior = await queue.load(d)
    state = prior.state if prior else {}
    if prior:
        if prior.files != sig:
            raise BoxError("INPUT_CHANGED", "Input changed since previous attempt", 409)
        if state.get("prompt_version", PROMPT_VERSION) != PROMPT_VERSION:
            raise BoxError("CHECKPOINT_INCOMPATIBLE", "Different agent prompt version", 409)
        if state.get("prompt_version") and (
            len(state.get("codes", [])) != len(state.get("replay_digests", []))
        ):
            raise BoxError("CHECKPOINT_INVALID", "Missing output digests", 409)
        if not prior.dirty:
            try:
                attached = await client.attach(prior.session_id)
            except BoxError as exc:
                if exc.status != 404:
                    raise
            else:
                if (
                    client.generation == prior.generation
                    and (attached or {}).get("status", "ready") == "ready"
                ):
                    return GuardedSession(client, queue, d, prior)
                # Transition under the new delivery fence before detaching a stale kernel.
                prior.dirty = True
                await queue.save(d, prior)
                await client.close_session()
    await client.create_session()
    current = Checkpoint(
        state=state,
        session_id=client.session_id,
        generation=client.generation,
        files=sig,
        dirty=True,
    )
    # Also fence failure during upload/replay. On interruption a subsequent
    # attempt gets a fresh kernel, never a partially replayed one.
    await queue.save(d, current)
    for name, data in inputs.items():
        await client.upload(f"data/{name}", data)
    if state:
        codes = state.get("codes", [])
        statuses = state.get("code_statuses", [])
        digests = state.get("replay_digests")
        if len(codes) != len(statuses) or (digests is not None and len(codes) != len(digests)):
            raise BoxError("CHECKPOINT_INVALID", "Missing execution records", 409)
        for index, (code, expected) in enumerate(zip(codes, statuses, strict=True)):
            if expected not in {"ok", "error"}:
                raise BoxError("UNSAFE_REPLAY", "Cannot safely replay interrupted steps", 409)
            result = await client.execute(code)
            if (
                result["status"] != expected
                or client.generation != current.generation
                or result.get("kernel_restarted")
            ):
                raise BoxError("REPLAY_DIVERGED", "Replayed step had different status", 409)
            if digests is not None and replay_digest(result) != digests[index]:
                raise BoxError("REPLAY_DIVERGED", "Replayed step produced different output", 409)
        state.update(session_id=client.session_id, generation=client.generation)
        await queue.emit(d, "replayed", {"steps": len(codes), "session_id": client.session_id})
    current.dirty = False
    await queue.save(d, current)
    return GuardedSession(client, queue, d, current)


async def process(queue: TaskQueue, d: Delivery, finalizing: asyncio.Event | None = None) -> None:
    from agentbox.agent.codeact import CodeAct

    settings = queue.settings
    payload = dict(d.task["payload"])
    client = llm = None
    close_session = False
    try:

        async def emit(kind: str, data: dict[str, Any]) -> None:
            await queue.emit(d, kind, data)

        tenant = d.task["tenant"]
        inputs = await asyncio.to_thread(
            read_datasets,
            settings.data_dir,
            tenant,
            payload.get("files", []),
            settings.max_file_bytes,
        )
        payload["files"] = list(inputs)
        client = make_client(settings, d.task)
        session = await restore(queue, d, client, inputs)
        state = session.checkpoint.state
        llm = make_llm(settings, payload, state)
        result = await CodeAct(settings, llm).run(
            session,
            payload,
            emit=emit,
            checkpoint=session.save,
            resume=state or None,
            inputs=inputs,
        )
        result["scripted"] = settings.scripted
        # Keep plot-bearing sessions available for authenticated downloads
        # until DELETE or idle expiry; normal jobs release capacity immediately.
        if result.get("outputs"):
            result["session_id"] = session.session_id
        # The terminal write checks ownership atomically. Stop renewing before
        # XACK, so a late lease check cannot cancel the winner's client.close().
        if finalizing is not None:
            finalizing.set()
        won = await queue.finish(d, result)
        close_session = won and not result.get("outputs")
    except BoxError as exc:
        if exc.status >= 500 or exc.status == 429 or exc.code == "SESSION_BUSY":
            raise
        if finalizing is not None:
            finalizing.set()
        close_session = await queue.finish(d, {"status": "failed", "error": exc.code})
    finally:
        if llm is not None:
            with contextlib.suppress(Exception):
                await llm.aclose()
        if client is not None:
            with contextlib.suppress(Exception):
                if close_session:
                    await client.close()
                else:
                    await client.aclose()


async def run_delivery(queue: TaskQueue, d: Delivery) -> None:
    """Cancel stale work if XAUTOCLAIM moved it elsewhere."""

    finalizing = asyncio.Event()

    async def renew() -> None:
        while not finalizing.is_set():
            await asyncio.sleep(queue.settings.claim_idle_ms / 3000)
            if not finalizing.is_set():
                await queue.renew(d)

    work = asyncio.create_task(process(queue, d, finalizing))
    lease = asyncio.create_task(renew())
    try:
        done, _ = await asyncio.wait([work, lease], return_when=asyncio.FIRST_COMPLETED)
        await (work if work in done or finalizing.is_set() else lease)
    finally:
        for task in (work, lease):
            task.cancel()
        await asyncio.gather(work, lease, return_exceptions=True)


async def heartbeat(queue: TaskQueue, consumer: str) -> None:
    while True:
        try:
            await queue.redis.set(queue.key("worker:" + consumer), str(time.time()), ex=15)
            await queue.refresh_depth()
        except Exception as exc:
            event("heartbeat_error", reason=type(exc).__name__)
        await asyncio.sleep(4)


async def serve(settings: Settings) -> None:
    from prometheus_client import start_http_server
    from redis.asyncio import Redis

    if not settings.api_keys:
        raise ValueError("Provide AGENTBOX_API_KEYS to the worker and runtime")
    consumer = f"{socket.gethostname()}-{uuid4().hex}"
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    queue = TaskQueue(settings, redis)
    await queue.start()
    server, _ = start_http_server(settings.worker_metrics_port)
    beat = asyncio.create_task(heartbeat(queue, consumer))
    try:
        while True:
            d = None
            try:
                d = await queue.receive(consumer)
                if d:
                    event("processing", task_id=d.tid, trace_id=d.tid, attempt=d.attempt)
                    await run_delivery(queue, d)
            except LostLease:
                event("lease_lost", task_id=d.tid if d else None)
            except Exception as exc:
                # No XACK on failure. The pending item is retried after the
                # reclaim interval; the next attempt after max enters DLQ.
                event("worker_retry", task_id=d.tid if d else None, reason=type(exc).__name__)
                await asyncio.sleep(0.5)
    finally:
        beat.cancel()
        await asyncio.gather(beat, return_exceptions=True)
        await redis.aclose()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(serve(Settings()))
