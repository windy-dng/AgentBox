"""Use only synthetic evidence in pytest's temporary directory."""

import hashlib
import json

import pytest
import test_eval_evidence as fixtures

from agentbox.eval.evidence import digest
from agentbox.eval.paired import paired_report
from agentbox.eval.runner import write
from agentbox.eval.scorer import score, summary

evidence = fixtures.evidence


def _copy(fixture_data, name, wrong, **changes):
    folder, _, _, labels, _ = fixture_data
    dest = folder.parent / name
    dest.mkdir()
    meta = json.loads((folder / "frozen.json").read_text("utf8"))
    cfg = meta["config"]
    cfg["protocol"] = "codeact"
    cfg.update(changes)
    meta.update(run_id=name, configuration_sha256=digest(cfg))
    write(dest / "frozen.json", meta)
    rows = []
    for n, line in enumerate((folder / "per_question.jsonl").read_text("utf8").splitlines()):
        row = json.loads(line)
        path = dest / row["trace_path"]
        trace = json.loads((folder / path.name).read_text("utf8"))
        trace.update(run_id=name, configuration_sha256=digest(cfg))
        if n == wrong:
            row.update(answer="@n[7]", **score("@n[7]", labels[row["id"]]))
            trace["events"][-1]["data"]["answer"] = row["answer"]
        write(path, trace)
        row.update(trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
    (dest / "per_question.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    write(dest / "summary.json", {**meta, **summary(rows)})
    return dest


def test_same_questions(evidence):
    first, second = evidence[1]["test"]
    a = _copy(evidence, "a", 0)
    b = _copy(evidence, "b", 1, protocol="single_pass")
    c = _copy(evidence, "c", None, error_feedback=False)
    text = paired_report([a, b, c], evidence[-1])
    assert "完整留出集" in text and "TBD" in text
    assert f"|+0.00|1|1|0|{first}|{second}|" in text
    assert f"|+50.00|1|0|1|{first}|无|" in text
    (b / f"trace_{first}.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        paired_report([a, b], evidence[-1])


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"protocol": "scripted"},
        {"scripted": True},
        {"max_steps": 5, "error_feedback": False},
        {"token_budget": 1},
    ],
)
def test_reject_invalid_pairs(evidence, changes):
    a = _copy(evidence, "a", 0)
    b = _copy(evidence, "b", 1, **changes)
    with pytest.raises(ValueError):
        paired_report([a, b], evidence[-1])
