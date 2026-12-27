"""Redis 7 Streams. One consumer group, atomic delivery ownership checks.

Each terminal mutation and its XACK/XDEL share one Redis script. A pending entry is
never acknowledged on interruption, so XAUTOCLAIM can recover it. Stream
length here counts pending + unclaimed jobs (the queue owns these streams).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.observability import metrics

from . import leases
from .admission import consume
from .checkpoint import Checkpoint, file_names
from .idempotency import canonical, digest, existing_task, request_key

GROUP = "workers"
PRIORITIES = ("interactive", "batch")
TERMINAL = ("succeeded", "failed", "dead")
RETENTION = 86400


class LostLease(RuntimeError):
    """A newer attempt owns this task. Do not write or clean up its session."""


@dataclass(frozen=True)
class Delivery:
    tid: str
    stream: str
    entry: str
    consumer: str
    attempt: int
    task: dict[str, Any]


def valid_event_id(value: str) -> str:
    if not value:
        return "0-0"
    if not re.fullmatch(r"\d{1,20}(?:-\d{1,20})?", value, flags=re.ASCII) or any(
        int(k) >= 2**64 for k in value.split("-")
    ):
        raise BoxError("INVALID_EVENT_ID", "Last-Event-ID must be a Redis stream ID")
    return value


def unpack(data: dict[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {k: v for k, v in data.items() if k not in {"owner"}}
    for key in ("usage", "result", "payload"):
        result[key] = json.loads(data.get(key, "null"))
    for key in ("created_at", "started_at", "finished_at"):
        result[key] = float(data[key]) if data.get(key) else None
    result["attempts"] = int(data.get("attempts", "0"))
    return result


class TaskQueue:
    def __init__(self, settings: Settings, redis: Any) -> None:
        self.settings = settings
        self.redis = redis
        self.prefix = (settings.namespace.rstrip(":") + ":") if settings.namespace else ""
        self.cursors = {"interactive": "0-0", "batch": "0-0"}

    def key(self, name: str) -> str:
        return self.prefix + name

    def stream(self, priority: str) -> str:
        return self.key("tasks:" + priority)

    def _event(self, p: Any, tid: str, kind: str, data: dict[str, Any]) -> None:
        if not re.fullmatch(r"[\w.:_-]{1,64}", kind):
            raise ValueError("Invalid task event type")
        p.xadd(
            self.key(f"task:{tid}:events"),
            {"type": kind, "data": canonical(data)},
            maxlen=self.settings.task_event_limit,
            approximate=False,
        )

    async def start(self) -> None:
        for priority in PRIORITIES:
            try:
                await self.redis.xgroup_create(
                    self.stream(priority), GROUP, id="0-0", mkstream=True
                )
            except Exception as exc:
                if "BUSYGROUP" not in str(exc):
                    raise
        await self.refresh_depth()

    async def refresh_depth(self) -> None:
        for priority in PRIORITIES:
            size = await self.redis.xlen(self.stream(priority))
            metrics.queue_depth.labels(stream=priority).set(size)

    async def submit(
        self, tenant: str, body: dict[str, Any], idem_key: str | None = None
    ) -> dict[str, Any]:
        priority = body.get("priority", "interactive")
        payload = body.get("payload", {})
        if priority not in PRIORITIES or body.get("kind", "agent_run") != "agent_run":
            raise BoxError("INVALID_TASK", "Unsupported kind or priority")
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("question"), str)
            or not payload["question"].strip()
        ):
            raise BoxError("INVALID_TASK", "Expected question")
        if not isinstance(payload.get("files", []), list):
            raise BoxError("INVALID_PATH", "Expected a list of files")
        file_names(payload.get("files", []))
        cfg = self.settings
        tid = uuid4().hex
        idem = self.key(request_key(tenant, idem_key)) if idem_key is not None else None
        fingerprint = digest({"priority": priority, "payload": payload})
        bucket = self.key("bucket:" + digest(tenant))
        streams = [self.stream(k) for k in PRIORITIES]
        # WATCH all capacity inputs so concurrent producers cannot both admit
        # the last slot. XDEL on completion releases that slot.
        watched = ([idem] if idem else []) + ([bucket, *streams] if cfg.admission_enabled else [])
        for retry in range(64):
            try:
                async with self.redis.pipeline(transaction=True) as p:
                    if watched:
                        await p.watch(*watched)
                    if idem:
                        raw = await p.get(idem)
                        if raw:
                            return {
                                "task_id": existing_task(raw, fingerprint),
                                "deduplicated": True,
                            }
                    if cfg.admission_enabled:
                        sec, us = await p.time()
                        # WATCH only detects concurrent writes at EXEC. Validate even a
                        # rejection, otherwise an identical submission that just won
                        # the last token or slot can be reported as HTTP 429.
                        try:
                            state = consume(
                                await p.hgetall(bucket),
                                sec + us / 1e6,
                                cfg.rate_limit_rps,
                                cfg.rate_limit_burst,
                            )
                            depths = [await p.xlen(s) for s in streams]
                            if sum(depths) >= cfg.max_queue_depth:
                                raise BoxError("CAPACITY_EXCEEDED", "Task queue is full", 429)
                        except BoxError:
                            p.multi()
                            p.ping()
                            await p.execute()
                            raise
                        for k, d in zip(PRIORITIES, depths, strict=True):
                            metrics.queue_depth.labels(stream=k).set(d + int(k == priority))
                    p.multi()
                    if cfg.admission_enabled:
                        p.hset(bucket, mapping=state)
                        p.expire(
                            bucket, max(1, math.ceil(cfg.rate_limit_burst / cfg.rate_limit_rps) + 1)
                        )
                    if idem:
                        p.set(
                            idem,
                            canonical({"task_id": tid, "fingerprint": fingerprint}),
                            nx=True,
                            ex=RETENTION,
                        )
                    p.hset(
                        self.key("task:" + tid),
                        mapping={
                            "id": tid,
                            "task_id": tid,
                            "tenant": tenant,
                            "kind": "agent_run",
                            "priority": priority,
                            "payload": canonical(payload),
                            "status": "queued",
                            "attempts": 0,
                            "usage": canonical({"prompt_tokens": 0, "completion_tokens": 0}),
                            "created_at": time.time(),
                        },
                    )
                    p.xadd(self.stream(priority), {"task_id": tid})
                    self._event(p, tid, "queued", {"task_id": tid})
                    await p.execute()
                    return {"task_id": tid, "deduplicated": False}
            except BoxError as exc:
                metrics.capacity_rejections_total.labels(reason=exc.code).inc()
                raise
            except Exception as exc:
                if type(exc).__name__ != "WatchError":
                    raise
                await asyncio.sleep(min(retry * 0.001, 0.025))
        raise BoxError("CAPACITY_EXCEEDED", "Concurrent admissions, retry later", 429)

    async def get(self, tenant: str, tid: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{32}", tid):
            raise BoxError("NOT_FOUND", "Unknown task", 404)
        data = await self.redis.hgetall(self.key("task:" + tid))
        if not data or data.get("tenant") != tenant:
            raise BoxError("NOT_FOUND", "Unknown task", 404)
        return unpack(data)

    async def events(
        self, tenant: str, tid: str, last_id: str = "0-0"
    ) -> AsyncIterator[tuple[str, str, dict[str, Any]]]:
        cursor = valid_event_id(last_id)
        stream = self.key(f"task:{tid}:events")
        while True:
            task = await self.get(tenant, tid)
            terminal = task["status"] in TERMINAL
            chunks = await self.redis.xread(
                {stream: cursor}, count=100, block=None if terminal else 1200
            )
            for _, entries in chunks:
                for cursor, fields in entries:
                    yield cursor, fields["type"], json.loads(fields["data"])
            if terminal and not chunks:
                return

    async def receive(
        self, consumer: str, *, reclaim: bool = True, block_ms: int = 300
    ) -> Delivery | None:
        if reclaim:
            for k in PRIORITIES:
                stream = self.stream(k)
                reply = await self.redis.xautoclaim(
                    stream, GROUP, consumer, self.settings.claim_idle_ms, self.cursors[k], count=1
                )
                self.cursors[k] = reply[0]
                if reply[1]:
                    return await self._begin(consumer, stream, *reply[1][0])
        for k in PRIORITIES:
            stream = self.stream(k)
            reply = await self.redis.xreadgroup(
                GROUP,
                consumer,
                {stream: ">"},
                count=1,
                block=block_ms if k == "batch" and block_ms > 0 else None,
            )
            if reply:
                return await self._begin(consumer, stream, *reply[0][1][0])
        return None

    async def _begin(
        self, consumer: str, stream: str, entry: str, fields: dict[str, str]
    ) -> Delivery | None:
        tid = fields["task_id"]
        key = self.key("task:" + tid)
        raw = await self.redis.eval(
            leases.BEGIN,
            3,
            stream,
            key,
            self.key(f"task:{tid}:events"),
            GROUP,
            consumer,
            entry,
            time.time(),
            self.settings.task_event_limit,
        )
        if not raw:
            return None
        data = dict(zip(raw[::2], raw[1::2], strict=True))
        n = int(data["attempts"])
        delivery = Delivery(tid, stream, entry, consumer, n, unpack(data))
        if n > self.settings.max_attempts:
            await self.finish(delivery, {"status": "dead", "error": "MAX_ATTEMPTS"})
            return None
        return delivery

    async def _owned(self, d: Delivery, script: str, keys: list[str], *args: Any) -> None:
        # XAUTOCLAIM can change the pending owner before the task hash is updated.
        # Both must still match at the instant of the write.
        ok = await self.redis.eval(
            script,
            2 + len(keys),
            d.stream,
            self.key("task:" + d.tid),
            *keys,
            GROUP,
            d.consumer,
            d.entry,
            d.attempt,
            *args,
        )
        if not ok:
            raise LostLease(d.tid)

    async def renew(self, d: Delivery) -> None:
        await self._owned(d, leases.RENEW, [])

    async def emit(self, d: Delivery, kind: str, data: dict[str, Any]) -> None:
        if not re.fullmatch(r"[\w.:_-]{1,64}", kind):
            raise ValueError("Invalid task event type")
        await self._owned(
            d,
            leases.EMIT,
            [self.key(f"task:{d.tid}:events")],
            self.settings.task_event_limit,
            kind,
            canonical(data),
        )

    async def save(self, d: Delivery, checkpoint: Checkpoint) -> None:
        await self._owned(d, leases.SAVE, [self.key("ckpt:" + d.tid)], checkpoint.encode())

    async def load(self, d: Delivery) -> Checkpoint | None:
        raw = await self.redis.get(self.key("ckpt:" + d.tid))
        return Checkpoint.model_validate_json(raw) if raw else None

    async def finish(self, d: Delivery, result: dict[str, Any]) -> bool:
        status = result["status"]
        if status not in TERMINAL:
            raise ValueError("Unexpected terminal status")
        now = time.time()
        usage = result.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0}

        event = dict(
            task_id=d.tid,
            status=status,
            answer=result.get("answer"),
            error=result.get("error"),
            usage=usage,
        )
        # Reconnecting after "answer" must not lose how the answer was checked.
        for key in (
            "verification",
            "evidence_step",
            "evidence_corrections",
            "group_sum_check",
            "column_hint_count",
            "column_helper_ready",
            "retry_guard",
            "retry_block_count",
        ):
            if key in result:
                event[key] = result[key]
        try:
            await self._owned(
                d,
                leases.FINISH,
                [self.key(f"task:{d.tid}:events"), self.key("ckpt:" + d.tid), self.stream("dead")],
                status,
                canonical(result),
                canonical(usage),
                now,
                self.settings.max_queue_depth,
                d.tid,
                str(result.get("error") or "MAX_ATTEMPTS"),
                self.settings.task_event_limit,
                canonical(event),
                RETENTION,
            )
        except LostLease:
            metrics.task_duplicate_completions_total.inc()
            return False
        metrics.task_attempts.observe(d.attempt)
        metrics.tasks_total.labels(status=status).inc()
        metrics.record_answer_check(result)
        metrics.task_duration_seconds.labels(priority=d.task["priority"]).observe(
            max(0.0, now - d.task["created_at"])
        )
        return True
