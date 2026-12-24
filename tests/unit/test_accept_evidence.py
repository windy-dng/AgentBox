"""Fail closed when the measurements lack a terminal event or use the wrong data."""

import copy
import hashlib

import pytest

from bench.acceptance import mcp_results, measured
from bench.light import _metrics, _summarized


def test_reject_edited_cold_and_warm_metrics():
    rows = [{"status": "ok", "source": "warm", "ms": t} for t in [1.0, 2.0]]
    batch = {"records": rows, "metrics": _metrics(rows, 0.5)}
    record = _summarized([copy.deepcopy(batch) for _ in range(3)], rows[0], 1, "warm")
    assert measured(record, "warm", 1)["p50_ms"] == 1
    with pytest.raises(ValueError):
        measured(record, "cold", 1)
    record["rounds"][0]["records"][0]["ms"] = 5.0
    with pytest.raises(ValueError):
        measured(record, "warm", 1)


def test_reject_unsupported_overload_status():
    rows = [{"status": "busy", "rejected": True, "http_status": 500, "ms": 1.0} for _ in range(8)]
    rnd = {"records": rows, "metrics": _metrics(rows, 0.1)}
    record = _summarized([rnd] * 3, {"status": "ok"}, 8, None)
    with pytest.raises(ValueError, match="rejection"):
        measured(record, None, 8)


def test_mcp_requires_matching_binary_and_cleanup():
    calls = [
        "create_session",
        "upload_file",
        "execute_code",
        "execute_code",
        "download_file",
        "download_file",
        "close_session",
    ]
    record = dict(
        client="mcp.ClientSession",
        transport="stdio",
        server="FastMCP",
        tools=sorted(set(calls)),
        successful_calls=calls,
        input_sha256=hashlib.sha256(b"group,value\nA,3\nB,7\n").hexdigest(),
        output_sha256=hashlib.sha256(b"10\n").hexdigest(),
        state_retained=True,
        invalid_path_rejected=True,
        closed_session_rejected=True,
        post_close_http_status=404,
        row_count=2,
        total=10,
    )
    mcp_results(record)
    for change in [
        {"output_sha256": "wrong"},
        {"post_close_http_status": 200},
        {"state_retained": False},
    ]:
        with pytest.raises(ValueError):
            mcp_results({**record, **change})
