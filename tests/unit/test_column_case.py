"""Offline regression tests for the recorded post-hoc column diagnostic."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples import recheck_columns as probe

ROOT = Path(__file__).resolve().parents[2]


def test_column_case_replays_outside_project_without_dependencies(tmp_path: Path):
    command = [
        sys.executable,
        "-B",
        "-I",
        "-S",
        "-X",
        "utf8",
        str(ROOT / "examples/recheck_columns.py"),
    ]
    plan = subprocess.check_output(command, cwd=tmp_path, timeout=15)
    assert json.loads(plan) == {
        "mode": "plan",
        "question_id": 590,
        "column_hints": [False, True],
        "model_calls": 0,
    }
    text = subprocess.check_output(
        command + ["--show"], cwd=tmp_path, timeout=15, text=True, encoding="utf8"
    )
    assert text == (ROOT / "docs/column-case.md").read_text("utf8")
    assert not list(tmp_path.iterdir())


def test_assignment_check_never_runs_expressions():
    literal = "features = ['amount ', 'date']\ntarget = 'result'\nraise RuntimeError()"
    assert probe.literal_columns(literal) == ("amount ", "date", "result")
    for cell in [
        "features = compute()\ntarget = 'result'",
        "features = ['a', unknown]\ntarget = 'result'",
        "features = ['a']\ntarget = f'{value}'",
        "features = ['a']\ntarget = 'r'\ntarget = 'new'",
        "features = ['a']",
        "features = ['a'",
        "x" * 65537,
    ]:
        assert probe.literal_columns(cell) is None


def test_header_lookup_refuses_collisions_and_keeps_original_labels():
    headers = ["ID", "ID ", "  score", "zone ", "category", "a b"]
    unmodified = headers.copy()
    counts = probe.count_lookups(headers, ("ID", "score", "zone ", "ab", "category", " "))
    assert counts == {
        "requested": 6,
        "exact": 3,
        "strip_headers_only": 2,
        "unique_trimmed": 3,
        "ambiguous": 1,
        "missing": 2,
    }
    assert headers == unmodified


def test_recorded_failure_is_counted_and_trace_hashes_are_separate():
    doc = json.loads((ROOT / "docs/column-case.json").read_text("utf8"))
    assert (
        doc["source"]
        == json.loads((ROOT / "docs/column-diagnostics.json").read_text("utf8"))["source"]
    )
    assert doc["same_literal_keys"] and not doc["same_first_code"]
    assert len({case["trace_sha256"] for case in doc["cases"]}) == 2
    assert all(case["error"] == "repeat_limit" and not case["matched"] for case in doc["cases"])
    for key, value in [("matched", True), ("turns", 0), ("hint_steps", [1])]:
        bad = copy.deepcopy(doc)
        bad["cases"][0][key] = value
        with pytest.raises(ValueError):
            probe.render(bad)
    doc["lookup_counts"][0]["ambiguous"] += 1
    with pytest.raises(ValueError):
        probe.render(doc)


def test_diagnostic_counter_consistency():
    step = {"step": 1, "status": "error", "observation": "error", "usage": {"prompt_tokens": 3}}
    raw = {
        "trace": [step],
        "steps": 1,
        "usage_complete": True,
        "usage": {"prompt_tokens": 3},
        "status": "failed",
        "execution_errors": 1,
        "error": "max_steps",
        "verification": "unverified",
    }
    row = probe.summarize(False, raw, ["KeyError"], False)
    assert row["tokens"] == 3 and row["analysis_exceptions"] == ["KeyError"]
    for change in [
        {"steps": 2},
        {"usage_complete": False},
        {"usage": {"prompt_tokens": 4}},
        {"execution_errors": 0},
        {"column_hint_count": 1},
    ]:
        with pytest.raises(ValueError):
            probe.summarize(False, {**raw, **change}, ["KeyError"], False)
    with pytest.raises(ValueError):
        probe.summarize(False, raw, ["KeyError"], True)


def test_audit_only_accepts_a_local_directory_name():
    with pytest.raises(ValueError, match="directory name"):
        probe.audit("../results")
