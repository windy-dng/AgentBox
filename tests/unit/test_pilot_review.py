"""Validation and interruption behavior. All examples use synthetic observations."""

import hashlib
import json

import pytest
import test_eval_evidence as fixtures
from test_agent import run as turns

from agentbox.agent.review import issue
from agentbox.eval.evidence import read_metadata, verified_rows
from agentbox.eval.runner import commit_rows, write

evidence = fixtures.evidence
OK = {"status": "ok"}
CELL = "\x60\x60\x60python\nprint(x)\n\x60\x60\x60"
JOB = {"files": ["items.csv"], "format": "@n[number]"}


def test_correction_after_execution_and_no_second_execution():
    raw, _, box, _, events = turns(
        [CELL, "@n[7]", "FINAL ANSWER: @n[7]"],
        [OK, dict(OK, stdout="@n[7]")],
        payload=JOB,
        agent_mode="codeblock",
    )
    assert raw["answer"] == "@n[7]" and raw["steps"] == 3
    assert raw["trace"][1]["rejected_response"] == "@n[7]"
    assert len(box.codes) == 2 and events.count("format_correction") == 1
    failed, *_ = turns(
        [CELL, "@n[7]", "@n[7]"],
        [OK, dict(OK, stdout="@n[7]")],
        payload=JOB,
        agent_mode="codeblock",
    )
    assert failed["error"] == "invalid_action" and failed["format_corrections"] == 1


@pytest.mark.parametrize("value", ["NaN", "-inf", "Infinity"])
def test_nonfinite_cannot_pass_without_recomputation(value):
    bad = dict(OK, stdout=f"@n[{value}]")
    raw, model, *_ = turns(
        [CELL, "FINAL ANSWER: @n[8]"], [OK, bad], payload=JOB, agent_mode="codeblock"
    )
    assert raw["error"] == "unresolved_review" and raw["execution_errors"] == 0
    assert "非有限" in model.calls[-1]["messages"][-1]["content"]
    corrected, *_ = turns(
        [CELL, CELL.replace("print(x)", "print(y)"), "FINAL ANSWER: @n[8]"],
        [OK, bad, dict(OK, stdout="@n[8]")],
        payload=JOB,
        agent_mode="codeblock",
    )
    assert corrected["answer"] == "@n[8]" and corrected["trace"][0]["review_issue"] == "nonfinite"


def test_statistical_check_is_diagnostic():
    assert issue("p_value=df.x.corr(df.y)", "") == "coefficient_as_probability"
    assert issue("coefficient=df.x.corr(df.y)", "") is None
    assert issue("r,p_value=pearsonr(a,b)", "") is None
    assert issue("x='.corr()'", "@label[banana]") is None


def test_recover_valid_partial_jsonl_and_unicode(evidence):
    folder, split, q, labels, data = evidence
    meta = read_metadata(folder, split)
    rows = verified_rows(folder, meta, q, labels, data)
    rows[0]["note"] = "label\u2028line\u0085end\u2029"
    commit_rows(folder, rows[:1])
    orphan = rows[-1]
    trace = folder / orphan["trace_path"]
    record = json.loads(trace.read_text("utf8"))
    record["question_result"] = {k: v for k, v in orphan.items() if k != "trace_sha256"}
    write(trace, record)
    restored = verified_rows(folder, meta, q, labels, data, partial=True, recover=True)
    assert len(restored) == 2 and restored[0]["note"] == rows[0]["note"]
    assert restored[-1]["trace_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    record["question_result"]["answer"] = "@n[999]"
    write(trace, record)
    with pytest.raises(ValueError, match="Final event mismatch"):
        verified_rows(folder, meta, q, labels, data, partial=True, recover=True)


def test_empty_frame_guidance_and_real_error_separation():
    from agentbox.agent.review import guidance

    view = guidance(
        "nonfinite",
        "@z[nan]",
        "@z[value]",
        variables={"subset": {"type": "DataFrame", "shape": [0, 3]}},
    )
    assert "零行" in view and "value_counts" in view
    assert "零行" not in guidance(
        "nonfinite",
        "@z[nan]",
        "@z[value]",
        variables={"subset": {"type": "DataFrame", "shape": [12, 3]}},
    )
