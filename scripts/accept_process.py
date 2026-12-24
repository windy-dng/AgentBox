"""Child roles for accept_local only. Isolated, loopback, synthetic data, no API keys."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sys
from pathlib import Path

from redis.asyncio import Redis

from agentbox.agent.llm_client import ScriptedLLM, scripted_call
from agentbox.config import Settings
from agentbox.queue import worker
from agentbox.queue.streams import TaskQueue
from agentbox.sdk.client import AsyncAgentBox

TENANT = "acceptance"
A = "acc_value = 40\nprint(acc_value)"
B = "acc_seen = globals().get('acc_seen', 0) + 1\nprint(acc_value + 2, acc_seen)"


def config(tag: str, redis: str, stage: str, pooled: bool) -> Settings:
    if not re.fullmatch(r"[0-9a-f]{32}", tag) or not re.fullmatch(
        r"redis://127\.0\.0\.1:\d{1,5}/0", redis
    ):
        raise ValueError("Expected dedicated local test resources")
    return Settings(
        namespace="trial_" + tag,
        redis_url=redis,
        agentbox_api_keys="",
        llm_api_key="",
        scripted=True,
        agent_mode="tools",
        pool_enabled=pooled,
        pool_target_size=1,
        pool_max_total=4,
        max_sessions_per_tenant=4,
        create_concurrency=2,
        admission_enabled=True,
        max_queue_depth=4,
        rate_limit_rps=100,
        rate_limit_burst=200,
        claim_idle_ms=1800 if stage == "recovery" else 30000,
        release_policy="destroy",
        data_dir=Path(__file__).resolve().parents[1] / ".tmp" / ("accept_" + tag),
    )


async def runtime(cfg: Settings, db: Redis, q: TaskQueue) -> None:
    import uvicorn
    from fastapi import Request
    from fastapi.responses import JSONResponse

    from agentbox.api.app import create_app, tenant_for
    from agentbox.runtime.session_manager import SessionManager

    manager = SessionManager(cfg, db)
    app = create_app(cfg, manager=manager, queue=q)
    app.dependency_overrides[tenant_for] = lambda: TENANT
    app.state.redis = db
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

        @app.middleware("http")
        async def local_test(req: Request, call_next):
            if (
                not req.client
                or req.client.host != "127.0.0.1"
                or req.headers.get("host") != f"127.0.0.1:{port}"
                or any(
                    k in req.headers
                    for k in ("origin", "referer", "sec-fetch-site", "authorization")
                )
            ):
                return JSONResponse({"test": "local-only"}, status_code=403)
            return await call_next(req)

        await manager.start()
        try:
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    log_level="error",
                    access_log=False,
                    proxy_headers=False,
                    ws="none",
                    lifespan="off",
                )
            )
            task = asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Local Uvicorn did not start")
                await asyncio.sleep(0.03)
            print(json.dumps({"url": f"http://127.0.0.1:{port}"}), flush=True)
            try:
                await asyncio.wait_for(asyncio.to_thread(sys.stdin.readline), timeout=1200)
            finally:
                server.should_exit = True
                await asyncio.wait_for(task, timeout=15)
        finally:
            await manager.shutdown()


def fixed_model(cfg, payload, state):
    replies = [scripted_call(A, "first"), scripted_call(B, "second"), "@answer[42]"]
    return ScriptedLLM(replies[state.get("steps", 0) :])


async def consume(cfg: Settings, q: TaskQueue, options: dict) -> None:
    from bench.envinfo import local_port

    url = options["base"]
    local_port(url)
    role = options["role"]
    worker.make_client = lambda *_: AsyncAgentBox(url, retry_429=False)
    if role == "load":
        print('{"ready":true}', flush=True)
        while True:
            d = await q.receive(options["name"], block_ms=60)
            if d:
                await worker.run_delivery(q, d)
    worker.make_llm = fixed_model
    async with asyncio.timeout(35):
        while not (d := await q.receive(role, block_ms=0)):
            await asyncio.sleep(0.05)
    if d.tid != options["tid"]:
        raise RuntimeError("Unexpected task")
    if role == "victim":
        # Kill only this worker after a real Redis save or immediately after a real cell.
        original = q.save

        async def stop_after_save(delivery, cp):
            await original(delivery, cp)
            if not cp.dirty and cp.state.get("steps") == 1 and options["fault"] != "dirty":
                os._exit(73)

        q.save = stop_after_save
        execute = worker.GuardedSession.execute

        async def stop_after_cell(self, code, timeout_s=None):
            result = await execute(self, code, timeout_s)
            if code == B and result["status"] == "ok" and options["fault"] == "dirty":
                os._exit(74)
            return result

        worker.GuardedSession.execute = stop_after_cell
    elif role == "successor":
        await q.redis.set(q.key("acquired:" + d.tid), json.dumps([d.entry, d.attempt]))
        async with asyncio.timeout(15):
            while not await q.redis.get(q.key("go:" + d.tid)):
                await q.renew(d)
                await asyncio.sleep(0.08)
    else:
        raise ValueError("Unknown role")
    await worker.run_delivery(q, d)


async def main() -> None:
    tag = os.environ["AGENTBOX_VERIFY_RUN"]
    options = json.loads(sys.stdin.readline())
    cfg = config(
        tag, os.environ["AGENTBOX_TEST_REDIS_URL"], options["stage"], options.get("pooled", False)
    )
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", cfg.sandbox_image) or not cfg.scripted:
        raise RuntimeError("Local pinned sandbox required")
    db = Redis.from_url(cfg.redis_url, decode_responses=True)
    try:
        q = TaskQueue(cfg, db)
        await q.start()
        if options["role"] == "runtime":
            await runtime(cfg, db, q)
        else:
            await consume(cfg, q, options)
    finally:
        await db.aclose()


if __name__ == "__main__":
    asyncio.run(main())
