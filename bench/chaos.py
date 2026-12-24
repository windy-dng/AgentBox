"""Explicitly destructive to two declared LOCAL disposable compose services only.

No image pulls, compose changes or daemon configuration. Require two running scripted replicas.
A restarted worker or runtime may lose in-flight requests. Never use on a shared deployment.
"""

from __future__ import annotations

import asyncio
import random
import time
from argparse import Namespace
from statistics import mean
from typing import Any

import httpx

from agentbox.errors import BoxError

from .common import command, make_client, medians, release
from .overload import QUESTION


def recovery(events: list[dict]) -> dict:
    """Redis event timestamps share a clock. Reclaim wait != time since process crash."""
    attempts = [int(x["id"].split("-")[0]) for x in events if x["event"] == "running"]
    terminals = sum(x["event"] == "done" for x in events)
    return {
        "retained_done": terminals,
        "reclaim_interval_ms": attempts[1] - attempts[0] if len(attempts) > 1 else None,
    }


def observed(rows: list[dict], retained: bool | None, n: int) -> dict:
    accepted = [x for x in rows if x.get("task_id")]
    pending = sum(x.get("status") not in {"succeeded", "failed", "dead"} for x in accepted)
    delays = [x["reclaim_interval_ms"] for x in rows if x.get("reclaim_interval_ms") is not None]
    all_done = bool(accepted) and all(x.get("retained_done", 0) >= 1 for x in accepted)
    return {
        "submitted": n,
        "accepted": len(accepted),
        "unresolved": pending,
        "succeeded": sum(x.get("correct") is True for x in accepted),
        "retried": sum(x.get("attempts", 0) > 1 for x in accepted),
        "mean_first_to_second_attempt_ms": mean(delays) if delays else None,
        "lost": 0 if all_done and not pending else None,
        "observed_duplicate_done_events": sum(x["retained_done"] - 1 for x in accepted)
        if all_done
        else None,
        "duplicate_completion_attempts": None,
        "variable_retained": int(retained) if retained is not None else None,
    }


async def probe(client: Any, sid: str, deadline: float) -> bool | None:
    while time.monotonic() < deadline:
        try:
            await client.attach(sid)
            out = await client.execute("print(agentbox_marker)")
            return out["status"] == "ok" and out["stdout"].strip() == "173"
        except (BoxError, httpx.HTTPError):
            await asyncio.sleep(0.5)
    return None


async def collect(client: Any, rows: list[dict], deadline: float) -> None:
    pending = {r["task_id"]: r for r in rows if "task_id" in r}
    while pending and time.monotonic() < deadline:
        for tid, row in list(pending.items()):
            if time.monotonic() >= deadline:
                break
            try:
                async with asyncio.timeout(5):
                    task = await client.get_task(tid)
                    row.update(status=task["status"], attempts=task["attempts"])
                    if task["status"] in {"succeeded", "failed", "dead"}:
                        result = task.get("result") or {}
                        row["correct"] = bool(
                            task["status"] == "succeeded"
                            and result.get("scripted")
                            and result.get("answer") == "@answer[42]"
                        )
                        events = [x async for x in client.stream_task_events(tid)]
                        row.update(recovery(events))
                        del pending[tid]
            except (BoxError, httpx.HTTPError, TimeoutError) as exc:
                row["last_poll_error"] = type(exc).__name__
        if pending:
            await asyncio.sleep(0.5)


async def trial(args: Namespace, runtime: Any, victim: Any) -> dict:
    client = make_client(args)
    try:
        await client.create_session(idle_ttl_s=args.deadline + 60)
        initial = await client.execute("agentbox_marker=173")
        if initial["status"] != "ok":
            raise RuntimeError("Variable probe did not initialize")
        rows = []
        for _ in range(args.n):
            try:
                async with asyncio.timeout(args.timeout):
                    item = await client.submit_task(QUESTION)
                    rows.append({"task_id": item["task_id"], "status": "submitted"})
            except (httpx.HTTPError, BoxError, TimeoutError) as exc:
                rows.append({"submission_error": type(exc).__name__})
        if not any("task_id" in r for r in rows):
            raise RuntimeError("No tasks were admitted. Stack left running.")
        deadline = time.monotonic() + args.deadline
        # Docker restart with zero grace forces interruption but also brings the worker back.
        await asyncio.to_thread(victim.restart, timeout=0)
        await asyncio.to_thread(runtime.restart, timeout=3)
        retained = await probe(client, client.session_id, deadline)
        await collect(client, rows, deadline)
        return {
            "metrics": observed(rows, retained, args.n),
            "records": rows,
            "interrupted_worker": victim.short_id,
        }
    finally:
        await release(client)


async def run(args: Namespace, meta: dict, runtime: Any, workers: list) -> dict:
    if not (args.run_local and args.restart_local_services and len(workers) >= 2):
        raise ValueError("Need explicit interruption opt-in and two dedicated scripted replicas")
    client = make_client(args)
    try:
        warm = await client.submit_task(QUESTION)
        rows = [{"task_id": warm["task_id"]}]
        await collect(client, rows, time.monotonic() + args.deadline)
        if not rows[0].get("correct"):
            raise RuntimeError("Warmup must yield a verified scripted answer")
    finally:
        await client.aclose()
    rng = random.Random(20261213)
    rounds = [await trial(args, runtime, rng.choice(workers)) for _ in range(3)]
    return {
        "cases": [
            {"warmup": rows, "rounds": rounds, "median": medians([r["metrics"] for r in rounds])}
        ]
    }


if __name__ == "__main__":
    command("chaos", 500, run)
