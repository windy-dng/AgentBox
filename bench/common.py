"""Measurements use wall-clock durations. Never fabricate unavailable counters."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from statistics import median
from typing import Any

import httpx

from agentbox.errors import BoxError

from .envinfo import ROOT, docker_local, environment, local_port


def percentile(sample: list[float], q: float) -> float | None:
    if not sample:
        return None
    return sorted(sample)[max(0, math.ceil(q * len(sample)) - 1)]


def summarize(records: list[dict], elapsed_s: float) -> dict:
    good = [x for x in records if x["status"] == "ok"]
    ms = [x["ms"] for x in good]
    out = {
        "n": len(records),
        "success": len(ms),
        "elapsed_s": elapsed_s,
        "successful_per_second": len(ms) / elapsed_s if elapsed_s > 0 else None,
        "error_rate": 1 - len(ms) / len(records) if records else None,
        "rejection_rate": sum(x.get("rejected", False) for x in records) / len(records)
        if records
        else None,
        "timeout_rate": sum(x.get("timeout", False) for x in records) / len(records)
        if records
        else None,
    }
    out.update({f"p{i}_ms": percentile(ms, i / 100) for i in [50, 95, 99]})
    return out


def medians(rounds: list[dict]) -> dict:
    if len(rounds) != 3:
        raise ValueError("Need three measured rounds")

    def calc(key: str) -> float | None:
        values = [row.get(key) for row in rounds]
        if any(x is None for x in values):
            return None
        return median(values)

    return {k: calc(k) for k in rounds[0]}


def make_client(args: argparse.Namespace) -> Any:
    from agentbox.sdk.client import AsyncAgentBox

    return AsyncAgentBox(args.url, os.environ["AGENTBOX_API_KEY"], retry_429=False)


async def guarded(fn: Callable[[], Awaitable[dict]], timeout_s: float) -> dict:
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            data = await fn()
            result = {"status": "ok", **data}
    except BoxError as exc:
        result = {"status": exc.code, "rejected": exc.status == 429, "timeout": exc.status == 504}
    except (TimeoutError, httpx.TimeoutException):
        result = {"status": "timeout", "timeout": True}
    except httpx.HTTPError as exc:
        result = {"status": type(exc).__name__}
    result.setdefault("ms", 1000 * (time.perf_counter() - start))
    return result


async def sample(
    fn: Callable[[], Awaitable[dict]], n: int, concurrency: int, timeout_s: float
) -> dict:
    async def worker(count: int) -> list[dict]:
        return [await guarded(fn, timeout_s) for _ in range(count)]

    t0 = time.perf_counter()
    groups = await asyncio.gather(
        *[worker(n // concurrency + (i < n % concurrency)) for i in range(min(concurrency, n))]
    )
    elapsed = time.perf_counter() - t0
    rows = [r for g in groups for r in g]
    return {"metrics": summarize(rows, elapsed), "records": rows}


async def measure(
    fn: Callable[[], Awaitable[dict]], n: int, concurrency: int, timeout_s: float
) -> dict:
    warm = await guarded(fn, timeout_s)
    if warm["status"] != "ok":
        raise RuntimeError(f"Warmup failed: {warm['status']}")
    rounds = [await sample(fn, n, concurrency, timeout_s) for _ in range(3)]
    return {
        "concurrency": concurrency,
        "warmup": warm,
        "rounds": rounds,
        "median": medians([r["metrics"] for r in rounds]),
    }


async def release(client: Any) -> None:
    try:
        if client.session_id:
            await client.close()
    finally:
        await client.aclose()


def command(name: str, default_n: int, run: Callable[..., Awaitable[dict]]) -> None:
    p = argparse.ArgumentParser(
        description="Controlled local AgentBox test only. The workload is never run by default."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument(
        "--run-local", action="store_true", help="Explicitly allow a real local workload"
    )
    p.add_argument("--n", type=int, default=default_n, help="Number of trials per measured round")
    p.add_argument("--timeout", type=float, default=60)
    if name == "overload":
        p.add_argument(
            "--saturation", type=int, required=True, help="Observed saturation concurrency"
        )
    if name == "chaos":
        p.add_argument(
            "--restart-local-services",
            action="store_true",
            help="Allow one scripted worker interruption and runtime restart per round",
        )
        p.add_argument("--deadline", type=int, default=900)
    if name == "noisy_neighbor":
        p.add_argument("--with-interference", action="store_true")
        p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    if not args.run_local:
        p.error("Use --run-local only on a dedicated local AgentBox test stack.")
    if name == "chaos" and (not args.restart_local_services or not 30 <= args.deadline <= 7200):
        p.error("Chaos requires --restart-local-services and deadline in [30,7200]")
    if not (
        1 <= args.n <= 10000
        and 1 <= args.timeout <= 600
        and 1 <= getattr(args, "concurrency", 1) <= 64
        and 1 <= getattr(args, "saturation", 1) <= 64
    ):
        p.error("Check trial count, concurrency and timeout")
    local_port(args.url)
    if not os.environ.get("AGENTBOX_API_KEY"):
        p.error("Supply an existing AGENTBOX_API_KEY")
    engine = docker_local()
    try:
        meta, runtime, workers = environment(engine, args.url, name in {"chaos", "overload"})
        ts = datetime.now(timezone.utc)
        result = asyncio.run(run(args, meta, runtime, workers))
        doc = dict(name=name, started_at=ts.isoformat(), env=meta, options=vars(args), **result)
        out = ROOT / "results" / "bench"
        out.mkdir(parents=True, exist_ok=True)
        file = out / f"{name}_{ts.strftime('%Y%m%d_%H%M%S_%f')}.json"
        file.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")
        print(file)
    finally:
        engine.close()
