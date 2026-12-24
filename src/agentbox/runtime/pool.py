from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import Any

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.observability import metrics

from .docker_client import DockerClient, Slot
from .sandbox import TEMPLATE

log = logging.getLogger(__name__)


class WarmPool:
    """One event loop owns the counters. total includes filling and leased containers."""

    def __init__(self, s: Settings, docker: DockerClient):
        self.s = s
        self.docker = docker
        self.warm: asyncio.Queue[Slot] = asyncio.Queue()
        self.total = 0
        self.semaphore = asyncio.Semaphore(s.create_concurrency)
        self.changed = asyncio.Event()
        self.builders: set[asyncio.Task[Any]] = set()
        self.stopping = False

    def gauge(self) -> None:
        metrics.pool_ready.labels(template=TEMPLATE).set(self.warm.qsize())

    async def _new(self) -> Slot:
        try:
            async with self.semaphore:
                return await self.docker.create()
        except BaseException:
            self.total -= 1
            self.changed.set()
            raise

    async def _warm(self) -> None:
        try:
            slot = await self._new()
            self.warm.put_nowait(slot)
            self.gauge()
            self.changed.set()
        except Exception as exc:
            log.warning("warm pool creation failed: %s", type(exc).__name__)

    def fill(self) -> None:
        if self.stopping or not self.s.pool_enabled:
            return
        n = min(
            self.s.pool_target_size - self.warm.qsize() - len(self.builders),
            self.s.pool_max_total - self.total,
        )
        for _ in range(n):
            self.total += 1
            job = asyncio.create_task(self._warm())
            self.builders.add(job)
            job.add_done_callback(self.builders.discard)

    async def acquire(self) -> tuple[Slot, str]:
        until = asyncio.get_running_loop().time() + self.s.acquire_timeout_s
        while not self.stopping:
            if not self.warm.empty():
                slot = self.warm.get_nowait()
                self.gauge()
                self.fill()
                try:
                    status = await slot.bridge.command("ping", 5)
                    if not status.get("ready"):
                        raise RuntimeError("not ready")
                    slot.generation = status["generation"]
                    return slot, "warm"
                except BaseException:
                    await self.release(slot)
                    raise
            if self.total < self.s.pool_max_total:
                self.total += 1
                return await self._new(), "cold"
            self.changed.clear()
            try:
                await asyncio.wait_for(
                    self.changed.wait(), until - asyncio.get_running_loop().time()
                )
            except TimeoutError:
                break
        metrics.capacity_rejections_total.labels(reason="pool").inc()
        raise BoxError("CAPACITY_EXCEEDED", "Sandbox capacity exhausted", 429)

    async def release(self, slot: Slot) -> None:
        # Both policies destroy the used container. For reset, replenish with a
        # fresh one: merely resetting Python leaves processes and tmpfs behind.
        await slot.destroy()
        self.total -= 1
        self.changed.set()
        self.fill()

    async def shutdown(self) -> None:
        self.stopping = True
        self.changed.set()
        await asyncio.gather(*self.builders, return_exceptions=True)
        while not self.warm.empty():
            with suppress(Exception):
                await self.release(self.warm.get_nowait())
        self.gauge()
