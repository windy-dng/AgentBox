from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from agentbox.observability import metrics

if TYPE_CHECKING:
    from .session_manager import SessionManager

log = logging.getLogger(__name__)


def record(outcome: str, sid: str) -> None:
    metrics.reconcile_total.labels(outcome=outcome).inc()
    log.info("session %s", outcome, extra={"session_id": sid})


def decoded(entries: dict[Any, Any]) -> dict[str, str]:
    def value(x: Any) -> str:
        return x.decode() if isinstance(x, bytes) else str(x)

    return {value(k): value(v) for k, v in entries.items()}


async def reconcile(manager: SessionManager) -> None:
    from .session_manager import Session

    redis = manager.redis
    if redis is None:
        return
    await redis.ping()
    pending = {}
    async for key in redis.scan_iter(match=f"{manager.prefix}session:*"):
        row = decoded(await redis.hgetall(key))
        if row and row.get("status") != "closed":
            entry = Session.model_validate(row)
            pending[entry.container_id] = entry
    containers = await asyncio.to_thread(manager.docker.list_owned)
    for c in containers:
        sid = c.labels.get("agentbox.session_id", "")
        saved = pending.get(c.id)
        if saved is None:
            # Only the dedicated namespace belongs to this single runtime.
            if sid and c.labels.get("agentbox.template") == "python-ds":
                await asyncio.to_thread(c.remove, force=True, v=True)
                record("orphan_removed", sid)
            continue
        if c.status != "running" or sid != saved.id or saved.status == "error":
            continue
        try:
            slot = await manager.docker.attach(c, sid)
        except Exception:
            log.warning("bridge adoption failed", extra={"session_id": sid})
            continue
        # After uncertain death during execution never replay a non-idempotent command.
        if saved.status == "busy":
            slot.bridge.close()
            continue
        saved.generation = slot.generation
        saved.status = "ready"
        manager.pool.total += 1
        manager.entries[sid] = saved
        manager.slots[sid] = slot
        await manager.persist(saved)
        pending.pop(c.id)
        record("adopted", sid)
    for item in pending.values():
        item.status = "error"
        manager.entries[item.id] = item
        await manager.persist(item)
        record("marked_error", item.id)
        # Keep failed containers addressable for owner cleanup, never run code in them.
        for c in containers:
            if c.id == item.container_id and c.labels.get("agentbox.session_id") == item.id:
                manager.failed[item.id] = c
                manager.pool.total += 1
