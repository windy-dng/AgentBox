from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any, Literal

from pydantic import BaseModel

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.observability import metrics

from .docker_client import DockerClient, Slot
from .pool import WarmPool
from .reaper import reap
from .reconcile import reconcile
from .sandbox import TEMPLATE, transfer

log = logging.getLogger(__name__)


class Session(BaseModel):
    id: str
    tenant: str
    template: str
    container_id: str
    status: Literal["creating", "ready", "busy", "closed", "error"]
    created_at: float
    last_active_at: float
    idle_ttl_s: int
    generation: int
    acquire_source: Literal["warm", "cold"]


class SessionManager:
    """One owner/event loop per namespace. All execution is inside Docker."""

    def __init__(self, settings: Settings, redis: Any = None):
        self.s = settings
        self.redis = redis
        self.prefix = f"{settings.namespace}:"
        self.docker = DockerClient(settings)
        self.pool = WarmPool(settings, self.docker)
        self.entries: dict[str, Session] = {}
        self.slots: dict[str, Slot] = {}
        self.failed: dict[str, Any] = {}
        self.creating: Counter[str] = Counter()
        self.reaper: asyncio.Task[None] | None = None
        self.online = False

    async def start(self) -> None:
        if self.online:
            return
        await asyncio.to_thread(self.docker.open)
        await reconcile(self)
        self.online = True
        self.pool.fill()
        self._gauge()
        self.reaper = asyncio.create_task(reap(self))

    def _gauge(self) -> None:
        metrics.sessions_active.labels(template=TEMPLATE).set(len(self.slots))

    async def ready(self) -> bool:
        if not self.online:
            return False
        try:
            if self.redis is not None:
                await self.redis.ping()
            return bool(await asyncio.to_thread(self.docker.client.ping))
        except Exception:
            return False

    async def shutdown(self) -> None:
        self.online = False
        if self.reaper:
            self.reaper.cancel()
            with suppress(asyncio.CancelledError):
                await self.reaper
        await self.pool.shutdown()
        # Sessions backed by Redis survive runtime restart. Never leave local-only ones behind.
        for slot in self.slots.values():
            if self.redis is not None:
                slot.bridge.close()
            else:
                with suppress(Exception):
                    await slot.destroy()
        self.slots.clear()
        self._gauge()
        if self.docker.client:
            await asyncio.to_thread(self.docker.client.close)

    async def persist(self, entry: Session) -> None:
        if self.redis is None:
            return
        key = self.prefix + "session:" + entry.id
        index = self.prefix + "tenant_sessions:" + entry.tenant
        tx = self.redis.pipeline(transaction=True)
        tx.hset(key, mapping=entry.model_dump())
        if entry.status == "closed":
            tx.srem(index, entry.id)
            tx.expire(key, 86400)
        else:
            tx.sadd(index, entry.id)
        await tx.execute()

    async def create(
        self, tenant: str, template: str = TEMPLATE, idle_ttl_s: int | None = None
    ) -> dict[str, Any]:
        if not self.online:
            raise BoxError("RUNTIME_UNAVAILABLE", "Docker runtime is not ready", 503)
        if template not in (TEMPLATE, None):
            raise BoxError("INVALID_TEMPLATE", "Unknown template")
        if idle_ttl_s is not None and idle_ttl_s < 1:
            raise BoxError("INVALID_TTL", "Invalid idle TTL")
        active = sum(e.tenant == tenant for e in self.entries.values())
        if active + self.creating[tenant] >= self.s.max_sessions_per_tenant:
            metrics.capacity_rejections_total.labels(reason="tenant").inc()
            raise BoxError("CAPACITY_EXCEEDED", "Session quota exceeded", 429)
        self.creating[tenant] += 1
        start = time.monotonic()
        slot = None
        try:
            slot, source = await self.pool.acquire()
            now = time.time()
            item = Session(
                id=slot.id,
                tenant=tenant,
                template=TEMPLATE,
                container_id=slot.container.id,
                status="ready",
                created_at=now,
                last_active_at=now,
                idle_ttl_s=idle_ttl_s or self.s.default_idle_ttl_s,
                generation=slot.generation,
                acquire_source=source,
            )
            await self.persist(item)
            self.entries[slot.id] = item
            self.slots[slot.id] = slot
            self._gauge()
            elapsed = time.monotonic() - start
            metrics.session_acquire_seconds.labels(source=source).observe(elapsed)
            return dict(
                session_id=slot.id,
                status="ready",
                acquire_source=source,
                acquire_ms=elapsed * 1000,
                generation=slot.generation,
            )
        except BaseException:
            if slot:
                await self.pool.release(slot)
            raise
        finally:
            self.creating[tenant] -= 1

    def lookup(self, tenant: str, sid: str) -> Session:
        item = self.entries.get(sid)
        if item is None or item.tenant != tenant or item.status == "closed":
            raise BoxError("NOT_FOUND", "Session not found", 404)
        return item

    async def get(self, tenant: str, sid: str) -> dict[str, Any]:
        item = self.lookup(tenant, sid)
        return {"session_id": item.id, **item.model_dump(exclude={"container_id"})}

    async def close(self, tenant: str, sid: str) -> None:
        item = self.lookup(tenant, sid)
        if item.status == "busy":
            raise BoxError("SESSION_BUSY", "Session busy", 409)
        item.status = "closed"
        try:
            slot = self.slots.get(sid)
            if slot:
                await self.pool.release(slot)
                self.slots.pop(sid)
            elif sid in self.failed:
                await asyncio.to_thread(self.failed[sid].remove, force=True, v=True)
                self.failed.pop(sid)
                self.pool.total -= 1
            await self.persist(item)
        except BaseException:
            item.status = "error"
            raise
        self.entries.pop(sid)
        self._gauge()

    @asynccontextmanager
    async def lease(self, tenant: str, sid: str) -> AsyncIterator[Slot]:
        entry = self.lookup(tenant, sid)
        if entry.status == "busy":
            raise BoxError("SESSION_BUSY", "Session busy", 409)
        if entry.status != "ready":
            raise BoxError("SESSION_ERROR", "Close and recreate session", 409)
        slot = self.slots[sid]
        entry.status = "busy"
        try:
            await self.persist(entry)
            yield slot
        finally:
            entry.generation = slot.generation
            if entry.status == "busy":
                entry.status = "ready"
            entry.last_active_at = time.time()
            await self.persist(entry)

    async def interrupt(self, tenant: str, sid: str) -> dict[str, Any]:
        entry = self.lookup(tenant, sid)
        if entry.status != "busy":
            raise BoxError("NOT_RUNNING", "No active execution", 409)
        await self.slots[sid].bridge.interrupt()
        return {"status": "interrupt_requested"}

    async def restart(self, tenant: str, sid: str) -> dict[str, Any]:
        async with self.lease(tenant, sid) as slot:
            try:
                reply = await slot.bridge.command("restart", 55)
            except Exception as exc:
                self.entries[sid].status = "error"
                raise BoxError("SESSION_ERROR", "Restart failed", 503) from exc
            slot.generation = int(reply["generation"])
            metrics.kernel_restarts_total.labels(reason="manual").inc()
            return {"status": "ready", "generation": slot.generation}

    async def inspect_vars(self, tenant: str, sid: str) -> dict[str, Any]:
        async with self.lease(tenant, sid) as slot:
            reply = await slot.bridge.command("inspect_vars", 12)
            slot.generation = int(reply["generation"])
            return reply["variables"]

    async def upload(self, tenant: str, sid: str, path: str, data: bytes) -> dict[str, Any]:
        async with self.lease(tenant, sid) as slot:
            return await asyncio.to_thread(
                transfer, slot.container, "put", path, self.s.max_file_bytes, data
            )

    async def download(self, tenant: str, sid: str, path: str) -> bytes:
        async with self.lease(tenant, sid) as slot:
            return await asyncio.to_thread(
                transfer, slot.container, "get", path, self.s.max_file_bytes
            )

    async def list_files(self, tenant: str, sid: str, dir: str = ".") -> list[dict[str, Any]]:
        async with self.lease(tenant, sid) as slot:
            return await asyncio.to_thread(
                transfer, slot.container, "list", dir, self.s.max_file_bytes
            )

    async def _repair(self, slot: Slot) -> None:
        with suppress(Exception):
            await slot.bridge.interrupt()
        try:
            slot.generation = await slot.bridge.reconnect()
        except Exception:
            self.entries[slot.id].status = "error"
            with suppress(Exception):
                await asyncio.to_thread(slot.container.restart, timeout=2)
            metrics.kernel_restarts_total.labels(reason="unknown").inc()

    async def stream(
        self, tenant: str, sid: str, code: str, timeout_s: float | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        timeout = self.s.default_exec_timeout_s if timeout_s is None else timeout_s
        if not math.isfinite(timeout) or not 0 < timeout <= self.s.max_exec_timeout_s:
            raise BoxError("INVALID_TIMEOUT", "Timeout outside allowed range")
        async with self.lease(tenant, sid) as slot:
            started = time.monotonic()
            original = slot.generation
            try:
                budget = timeout + self.s.interrupt_grace_s + 5
                async for event in slot.bridge.events(
                    "execute", budget, code=code, timeout_s=timeout
                ):
                    if event["type"] == "done":
                        final = event
                        break
                    yield event
                else:
                    raise EOFError("missing done")
            except (GeneratorExit, asyncio.CancelledError):
                await self._repair(slot)
                raise
            except Exception as exc:
                await self._repair(slot)
                if isinstance(exc, TimeoutError):
                    raise BoxError("EXEC_TIMEOUT", "Execution bridge timed out", 504) from exc
                raise BoxError(
                    "BRIDGE_LOST", "Execution outcome unknown, not replayed", 503
                ) from exc
            status = final["status"]
            if status == "kernel_died":
                try:
                    slot.generation = int((await slot.bridge.command("ping", 45))["generation"])
                except Exception:
                    self.entries[sid].status = "error"
                final["generation"] = slot.generation
            else:
                slot.generation = int(final["generation"])
            if status == "timeout":
                metrics.execute_timeouts_total.inc()
            metrics.execute_seconds.labels(status=status).observe(time.monotonic() - started)
            changed = slot.generation != original
            if changed:
                metrics.kernel_restarts_total.labels(reason="unknown").inc()
        # Release the lease before emitting 'done' so clients can issue the next request immediately.
        if changed:
            yield {"type": "kernel_restarted", "generation": slot.generation, "id": final["id"]}
        yield final
