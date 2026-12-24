"""Synthetic result validation only; no API, service, model, or Docker connections."""

from types import SimpleNamespace

import pytest

from bench.light import _evidence, _metrics, _summarized, _validate


def test_mixed_burst_counts_and_conditional_latency() -> None:
    rows = [
        {"status": "ok", "ms": 1000, "accepted": True, "queue_ms": 5},
        {"status": "ok", "ms": 1500, "accepted": True, "queue_ms": 302},
        {"status": "CAPACITY_EXCEEDED", "ms": 8, "rejected": True},
        {"status": "timeout", "ms": 9000, "timeout": True, "accepted": True},
    ]
    m = _metrics(rows, 10)
    assert m["n"] == 4 and m["accepted"] == 3 and m["success"] == 2
    assert m["errors"] == m["timeout"] == m["capacity_rejected"] == 1
    assert m["successful_per_second"] == 0.2
    assert m["rejection_rate"] == 0.25 and m["timeout_rate"] == 0.25
    assert m["p50_ms"] == 1000 and m["p95_ms"] == 1500
    assert m["reject_p95_ms"] == 8 and m["queue_p95_ms"] == 302
    assert _metrics(rows[2:], 1)["p95_ms"] is None


def test_evidence_requires_execution_and_one_matching_terminal_event() -> None:
    cell = {"code": "print(6*7)", "status": "ok", "observation": "status=ok\nstdout: 42\n"}
    done = {"task_id": "t", "status": "succeeded", "answer": "@answer[42]"}
    result = {**done, "scripted": True, "trace": [cell, {"status": "final"}]}
    task = {**done, "result": result, "created_at": 4, "started_at": 4.5, "finished_at": 6}
    events = [{"event": "done", "data": done}]
    measured = _evidence("t", task, events)
    assert measured["verified"] and measured["queue_ms"] == 500 and measured["worker_ms"] == 1500
    assert _evidence("t", {**task, "started_at": None}, events)["queue_ms"] is None
    assert not _evidence("t", task, events * 2)["verified"]
    assert not _evidence("t", task, [])["verified"]
    assert not _evidence("different", task, events)["verified"]
    assert not _evidence("t", {**task, "status": "failed"}, events)["verified"]
    result["scripted"] = False
    assert not _evidence("t", task, events)["verified"]
    result["scripted"] = True
    cell["observation"] = "stdout: 420"
    assert not _evidence("t", task, events)["verified"]


def test_actual_pool_source_and_warmup_exclusion() -> None:
    warmup = {"status": "ok", "source": "warm", "ms": 0.1}
    rounds = []
    for source in ("warm", "cold", "warm"):
        rows = [{"status": "ok", "source": source, "ms": 5}]
        rounds.append({"records": rows, "metrics": _metrics(rows, 0.2)})
    case = _summarized(rounds, warmup, 1, "warm")
    assert not case["passed"]
    assert case["totals"]["warm_hits"] == 2 and case["totals"]["cold_hits"] == 1
    assert case["totals"]["n"] == 3 and case["median"]["p50_ms"] == 5


def test_capacity_rejection_distinct_from_rate_limit() -> None:
    warmup = {"status": "ok", "ms": 100}
    rounds = []
    for index in range(3):
        rows = [
            {"task_id": str(index), "accepted": True, "status": "ok", "queue_ms": 0, "ms": 1},
            {"status": "CAPACITY_EXCEEDED", "rejected": True, "ms": 3},
        ]
        rounds.append({"records": rows, "metrics": _metrics(rows, 0.2)})
    assert _summarized(rounds, warmup, 8, None)["passed"]
    assert not _summarized(rounds, warmup, 4, None)["passed"]
    rounds[-1]["records"][1]["status"] = "RATE_LIMITED"
    assert not _summarized(rounds, warmup, 8, None)["passed"]


def test_no_external_endpoints_redirects_or_retry() -> None:
    http = SimpleNamespace(base_url="http://127.0.0.1:8080/", follow_redirects=False)
    client = SimpleNamespace(http=http, retry=False, session_id="")
    _validate(client)
    client.retry = True
    with pytest.raises(ValueError):
        _validate(client)
    client.retry = False
    http.follow_redirects = True
    with pytest.raises(ValueError):
        _validate(client)
    http.follow_redirects = False
    http.base_url = "https://example.org"
    with pytest.raises(ValueError):
        _validate(client)
