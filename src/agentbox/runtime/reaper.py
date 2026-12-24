from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session_manager import SessionManager

log = logging.getLogger(__name__)


async def reap_once(manager: SessionManager) -> None:
    now = time.time()
    for entry in list(manager.entries.values()):
        if entry.status in ("ready", "error") and now - entry.last_active_at >= entry.idle_ttl_s:
            try:
                await manager.close(entry.tenant, entry.id)
            except Exception as exc:
                log.warning("reap failed: %s", type(exc).__name__, extra={"session_id": entry.id})
    manager.pool.fill()


async def reap(manager: SessionManager) -> None:
    while True:
        await asyncio.sleep(10)
        await reap_once(manager)
