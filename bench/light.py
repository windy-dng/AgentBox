"""Small local bursts through the real API, Redis, scripted workers and sandboxes.

The owner of the test stack supplies clients and starts/stops the services.
Nothing is started, configured, or contacted by importing this module.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Any

import httpx

from agentbox.errors import BoxError
from agentbox.sdk.client import AsyncAgentBox

from .common import medians, percentile, summarize
from .envinfo import local_port
from .overload import QUESTION

ClientFactory = Callable[[], AsyncAgentBox]
WaitReady = Callable[[], Awaitable[None]]
Row = dict[str, Any]


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _validate(client: AsyncAgentBox) -> None:
    local_port(str(client.http.base_url))
    if client.retry or client.http.follow_redirects or client.session_id:
        raise ValueError("Fresh loopback client required, no redirects or 429 retries")


def _evidence(task_id: str, task: Row, events: list[Row]) -> Row:
    """The fixed answer alone would pass even if the Python cell never ran."""
    result = task.get("result") or {}
    done = [e["data"] for e in events if e["event"] == "done"]
    cells = [t for t in result.get("trace", []) if t.get("code")]
    stdout_matches = (
        len(cells) == 1 and "stdout: 42" in cells[0].get("observation", "").splitlines()
    )
    valid = (
        task.get("task_id") == task_id
        and task.get("status") == result.get("status") == "succeeded"
        and result.get("scripted") is True
        and result.get("answer") == "@answer[42]"
        and len(cells) == 1
        and cells[0].get("status") == "ok"
        and cells[0]["code"].strip() == "print(6*7)"
        and stdout_matches
        and len(done) == 1
        and done[0].get("task_id") == task_id
        and done[0].get("status") == "succeeded"
        and done[0].get("answer") == result["answer"]
    )
    submitted, started, finished = (
        task.get(key) for key in ("created_at", "started_at", "finished_at")
    )
    timed = all(
        isinstance(t, (float, int)) and math.isfinite(t) for t in (submitted, started, finished)
    )
    timed = timed and submitted <= started <= finished
    return {
        "status": "ok" if valid else "invalid_result",
        "terminal": task.get("status"),
        "attempts": task.get("attempts"),
        "created_at": submitted if timed else None,
        "started_at": started if timed else None,
        "finished_at": finished if timed else None,
        "answer_matches": result.get("answer") == "@answer[42]",
        "stdout_matches": stdout_matches,
        "queue_ms": 1000 * (started - submitted) if timed else None,
        "worker_ms": 1000 * (finished - started) if timed else None,
        "done_events": len(done),
        "executed_cells": len(cells),
        "scripted": result.get("scripted"),
        "verified": valid,
    }


async def _request(client: AsyncAgentBox, acquire: bool, timeout_s: float) -> Row:
    stage = "create" if acquire else "submit"
    start = time.perf_counter()
    row: Row = {}
    try:
        async with asyncio.timeout(timeout_s):
            if acquire:
                session = await client.create_session()
                row.update(
                    ms=_ms(start), source=session["acquire_source"], server_ms=session["acquire_ms"]
                )
                stage = "close"
                await client.close_session()
                row.update(status="ok")
            else:
                task = await client.submit_task(QUESTION)
                tid = task["task_id"]
                row.update(accepted=True, task_id=tid, submit_ms=_ms(start))
                stage = "sse"
                events = [event async for event in client.stream_task_events(tid)]
                row["stream_ms"] = _ms(start)
                stage = "readback"
                result = await client.get_task(tid)
                row.update(_evidence(tid, result, events))
    except BoxError as exc:
        row.update(
            status=exc.code,
            http_status=exc.status,
            timeout=exc.status == 504,
            rejected=stage == "submit" and exc.status == 429,
        )
    except (TimeoutError, httpx.TimeoutException):
        row.update(status="timeout", timeout=True)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row.update(status=type(exc).__name__)
    row.setdefault("ms", _ms(start))
    if row["status"] != "ok":
        row.update(failed_at=stage)
    return row


def _metrics(rows: list[Row], elapsed: float) -> Row:
    summary = summarize(rows, elapsed)
    rejected = [r for r in rows if r.get("rejected")]
    summary.update(
        accepted=sum(bool(r.get("accepted")) for r in rows),
        rejected=len(rejected),
        capacity_rejected=sum(r["status"] == "CAPACITY_EXCEEDED" for r in rejected),
        timeout=sum(bool(r.get("timeout")) for r in rows),
        errors=len(rows) - summary["success"] - len(rejected),
        success_rate=summary["success"] / len(rows) if rows else None,
        warm_hits=sum(r.get("source") == "warm" for r in rows),
        cold_hits=sum(r.get("source") == "cold" for r in rows),
    )
    for key in ("submit_ms", "queue_ms", "worker_ms", "stream_ms", "server_ms", "reject_ms"):
        samples = (
            [r["ms"] for r in rejected]
            if key == "reject_ms"
            else [r[key] for r in rows if r["status"] == "ok" and r.get(key) is not None]
        )
        for q in (50, 95):
            summary[f"{key[:-3]}_p{q}_ms"] = percentile(samples, q / 100)
    return summary


def _summarized(rounds: list[Row], warmup: Row, concurrency: int, source: str | None) -> Row:
    rows = [r for rnd in rounds for r in rnd["records"]]
    totals = _metrics(rows, sum(r["metrics"]["elapsed_s"] for r in rounds))
    if source:
        passed = all(r["status"] == "ok" and r.get("source") == source for r in [warmup, *rows])
    else:
        ids = [r["task_id"] for r in rows if r.get("accepted")]
        passed = (
            warmup["status"] == "ok"
            and len(set(ids)) == len(ids)
            and all(
                r["status"] == "ok"
                and r.get("queue_ms") is not None
                or (concurrency == 8 and r.get("rejected") and r["status"] == "CAPACITY_EXCEEDED")
                for r in rows
            )
            and all(rnd["metrics"]["success"] > 0 for rnd in rounds)
            and (concurrency != 8 or totals["capacity_rejected"] > 0)
        )
    return {
        "concurrency": concurrency,
        "expected_source": source,
        "overload": concurrency == 8,
        "warmup": warmup,
        "rounds": rounds,
        "median": medians([rnd["metrics"] for rnd in rounds]),
        "totals": totals,
        "outcomes": dict(Counter(r["status"] for r in rows)),
        "passed": passed,
    }


async def _round(
    factory: ClientFactory,
    source: str | None,
    width: int,
    timeout_s: float,
    before_acquire: WaitReady | None,
) -> Row:
    # Prepare the clients before launching a burst, to avoid timing TLS/client setup.
    async with AsyncExitStack() as stack:
        clients = []
        for _ in range(width):
            client = factory()
            stack.push_async_callback(client.aclose)
            _validate(client)
            clients.append(client)
        start = time.perf_counter()
        if source:
            rows = []
            for client in clients:
                if before_acquire:
                    async with asyncio.timeout(timeout_s):
                        await before_acquire()
                rows.append(await _request(client, True, timeout_s))
        else:
            rows = await asyncio.gather(*[_request(c, False, timeout_s) for c in clients])
        elapsed = time.perf_counter() - start
    return {"metrics": _metrics(rows, elapsed), "records": rows}


async def measure_light(
    client_factory: ClientFactory,
    *,
    pooled: bool,
    before_acquire: WaitReady | None = None,
    timeout_s: float = 90.0,
) -> Row:
    """Measure one dedicated stack. Use scripted workers and queue capacity four.

    Call once on each stack. A readiness callback lets the pool refill before
    measuring an acquisition. Misses are recorded under their actual source.
    """
    if not 1 <= timeout_s <= 180:
        raise ValueError("timeout_s must be between 1 and 180 seconds")

    async def case(source: str | None, width: int) -> Row:
        async def collect(n: int) -> Row:
            return await _round(client_factory, source, n, timeout_s, before_acquire)

        warmup = (await collect(1))["records"][0]
        if warmup["status"] != "ok":
            raise RuntimeError(f"Light benchmark warmup failed: {warmup['status']}")
        rounds = [await collect(width) for _ in range(3)]
        return _summarized(rounds, warmup, 1 if source else width, source)

    acquisition = await case("warm" if pooled else "cold", 2)
    tasks = [] if pooled else [await case(None, n) for n in (1, 2, 4, 8)]
    return {
        "passed": acquisition["passed"] and all(t["passed"] for t in tasks),
        "acquire": acquisition,
        "tasks": tasks,
        "method": {
            "rounds": 3,
            "excluded_warmups_per_case": 1,
            "session_latency": "POST /sessions excluding pool refill and DELETE",
            "workload": "scripted print(6*7), check cell status, stdout, done event and answer",
            "task_latency": "POST /tasks through SSE completion and verified terminal GET",
            "queue_latency": "worker first start minus task creation, server wall clock",
            "worker_latency": "server finish minus first start, before sandbox cleanup",
            "throughput": "verified successes per burst wall second excluding client setup",
            "percentiles": "nearest rank among successes, separate reject_* for rejected posts",
            "errors": "error_rate includes all non-successes, errors counts non-rejection failures",
            "overload": "8 simultaneous requests at queue capacity 4, no 429 retries",
            "scope": "small bursts, not sustained throughput or LLM inference",
        },
    }
