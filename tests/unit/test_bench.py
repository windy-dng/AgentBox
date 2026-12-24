"""Arithmetic and safeguards only. This module never runs the benchmark workloads."""

import asyncio

import pytest

from agentbox.errors import BoxError
from bench.chaos import observed, recovery
from bench.common import guarded, medians, summarize
from bench.envinfo import local_port, public_config
from bench.execute_throughput import knee


def test_percentile_and_denominators() -> None:
    rows = [
        {"status": "ok", "ms": 3},
        {"status": "ok", "ms": 8},
        {"status": "busy", "ms": 999, "rejected": True},
    ]
    summary = summarize(rows, 2)
    assert summary["p99_ms"] == 8 and summary["p50_ms"] == 3
    assert summary["successful_per_second"] == 1 and summary["rejection_rate"] == 1 / 3
    assert summarize([], 0)["p99_ms"] is None
    assert medians([{"a": 2, "b": 3}, {"a": 4, "b": None}, {"a": 3, "b": 5}]) == {"a": 3, "b": None}


def test_concurrency_knee() -> None:
    cases = [
        {"median": {"successful_per_second": n}, "concurrency": 2**i}
        for i, n in enumerate([1, 2, 4, 4.1])
    ]
    assert knee(cases) == 4
    assert knee(cases[:3]) is None


def test_safe_metadata() -> None:
    assert public_config(["PRIVATE_VALUE=discard", "POOL_ENABLED=false"]) == {
        "POOL_ENABLED": "false"
    }
    assert local_port("http://127.0.0.1:8000") == 8000
    for url in [
        "https://example.com",
        "http://127.0.0.1:8000@other:9000",
        "http://0.0.0.0:8000",
        "http://127.0.0.1:8000/other",
    ]:
        with pytest.raises(ValueError):
            local_port(url)


def test_recovery_unknown() -> None:
    events = [
        {"event": "running", "id": "5000-1"},
        {"event": "running", "id": "9100-0"},
        {"event": "done"},
    ]
    assert recovery(events) == {"retained_done": 1, "reclaim_interval_ms": 4100}
    partial = observed([{"task_id": "test", "status": "queued"}], None, 1)
    assert partial["unresolved"] == 1 and partial["lost"] is None
    assert (
        partial["variable_retained"] is None and partial["mean_first_to_second_attempt_ms"] is None
    )


def test_rejections() -> None:
    async def blocked() -> dict:
        raise BoxError("CAPACITY_EXCEEDED", "busy", 429)

    out = asyncio.run(guarded(blocked, 1))
    assert out["rejected"] and out["status"] == "CAPACITY_EXCEEDED"
