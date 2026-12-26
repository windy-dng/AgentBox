"""Only fixed model replies and sandbox results. No host execution of model code."""

import asyncio
import json

import pytest
from pydantic import ValidationError
from test_agent import SequenceSession, run

from agentbox.agent.codeact import CodeAct
from agentbox.agent.execution_evidence import (
    MAX_EVIDENCE_BYTES,
    capture,
    field_digest,
    replay_digest,
)
from agentbox.agent.llm_client import ScriptedLLM, scripted_call
from agentbox.api.schemas import Job
from agentbox.config import Settings

CONTRACT = "@region[name] @gap[number]"
GOOD = "@region[East]\n@gap[9]"
WRONG = "@region[East]\n@gap[10]"
TASK = {"files": ["sales.csv"], "format": CONTRACT}
STRICT = {**TASK, "require_evidence": True}
OK = {"status": "ok", "stdout": GOOD}
CELL = "```python\nprint(result)\n```"
FINAL = "FINAL ANSWER: "


@pytest.mark.parametrize("mode", ["codeblock", "tools"])
def test_discrepancy_requires_correction_but_does_not_reexecute(mode):
    first = CELL if mode == "codeblock" else scripted_call("print(result)")
    prefix = FINAL if mode == "codeblock" else ""
    raw, llm, box, states, events = run(
        [first, prefix + WRONG, prefix + "@gap[9] @region[East]"],
        [OK, OK],
        payload=TASK,
        agent_mode=mode,
    )
    assert raw["status"] == "succeeded" and raw["verification"] == "execution_matched"
    assert raw["answers"] == {"region": "East", "gap": "9"}
    assert raw["evidence_step"] == 1 and raw["steps"] == 3
    assert raw["evidence_corrections"] == 1 and raw["format_corrections"] == 0
    assert raw["trace"][1]["status"] == "evidence_mismatch"
    assert len(box.codes) == 2 and len(llm.calls) == 3
    assert "不一致" in llm.calls[-1]["messages"][-1]["content"]
    assert "evidence_correction" in events and events.count("answer") == 1
    assert states[-2]["evidence_correction_used"]
    assert len(states[-1]["replay_digests"]) == 2
    assert "stdout_fields_sha256" in raw["trace"][0]
    assert "evidence_reason" not in raw["trace"][0]


def test_does_not_reconstruct_from_lossy_observation_or_reuse_preview():
    raw, *_ = run(
        [CELL, FINAL + GOOD],
        [OK, OK],
        payload=STRICT,
        agent_mode="codeblock",
        head_chars=3,
        tail_chars=1,
    )
    assert GOOD not in raw["trace"][0]["observation"]
    assert raw["verification"] == "execution_matched"
    raw, *_ = run([FINAL + GOOD], [OK], payload=STRICT, agent_mode="codeblock")
    assert raw["error"] == "no_successful_execution"


@pytest.mark.parametrize(
    "last, reason",
    [
        ({"status": "error", "stdout": GOOD}, "execution_failed"),
        ({"status": "timeout", "stdout": GOOD}, "execution_failed"),
        ({**OK, "truncated": True}, "truncated"),
        ({"status": "ok", "stdout": "", "stderr": GOOD, "result": GOOD}, "missing_stdout"),
        ({"status": "ok", "stdout": "@gap[9]"}, "incomplete_fields"),
        ({"status": "ok", "stdout": GOOD + "@gap[9]"}, "incomplete_fields"),
        ({"status": "ok", "stdout": "log\n" + GOOD}, "incomplete_fields"),
        ({"status": "ok", "stdout": GOOD + " " * MAX_EVIDENCE_BYTES}, "oversize_stdout"),
    ],
)
def test_no_stale_results_or_partial_fields(last, reason):
    raw, *_ = run(
        [CELL, CELL, FINAL + GOOD],
        [OK, OK, last],
        payload=STRICT,
        agent_mode="codeblock",
        max_steps=3,
    )
    assert raw["error"] == "evidence_missing" and raw["evidence_step"] is None
    assert raw["verification"] == "unverified"
    assert raw["trace"][1]["evidence_reason"] == reason
    assert raw["answers"] == {} and raw["answer"] == ""


def test_missing_stdout_can_be_recomputed_once_in_strict_mode():
    no_fields = {"status": "ok", "stdout": "9"}
    raw, llm, *_ = run(
        [CELL, FINAL + GOOD, CELL, FINAL + GOOD],
        [OK, no_fields, OK],
        payload=STRICT,
        agent_mode="codeblock",
    )
    assert raw["evidence_step"] == 3 and raw["evidence_corrections"] == 1
    assert "必须先执行" in llm.calls[0]["messages"][0]["content"]
    assert "缺少完整" in llm.calls[2]["messages"][-1]["content"]
    compatible, *_ = run(
        [CELL, FINAL + GOOD], [OK, no_fields], payload=TASK, agent_mode="codeblock"
    )
    assert compatible["verification"] == "format_checked_only"
    assert compatible["evidence_step"] is None


def test_discrepancy_cannot_be_bypassed_by_switching_to_unstructured_print():
    raw, *_ = run(
        [CELL, FINAL + WRONG, CELL, FINAL + WRONG],
        [OK, OK, {"status": "ok", "stdout": "unrelated"}],
        payload=TASK,
        agent_mode="codeblock",
    )
    assert raw["error"] == "evidence_missing"
    assert raw["evidence_corrections"] == 1 and not raw["answer"]


def test_evidence_retry_limit_survives_checkpoint_and_preserves_budget():
    raw, _, _, states, events = run(
        [CELL, FINAL + WRONG, FINAL + WRONG],
        [OK, OK],
        payload=STRICT,
        agent_mode="codeblock",
    )
    assert raw["error"] == "evidence_mismatch" and events[-1] == "error"
    assert "answer" not in events and raw["evidence_corrections"] == 1
    checkpoint = json.loads(json.dumps(states[-2]))
    llm = ScriptedLLM([FINAL + WRONG])
    restored = asyncio.run(
        CodeAct(Settings(agent_mode="codeblock"), llm).run(
            SequenceSession(), STRICT, resume=checkpoint
        )
    )
    assert restored == raw and len(llm.calls) == 1
    no_room, *_ = run(
        [CELL, FINAL + WRONG], [OK, OK], payload=TASK, agent_mode="codeblock", max_steps=2
    )
    assert no_room["error"] == "evidence_mismatch" and not no_room["evidence_corrections"]


def test_format_and_evidence_corrections_are_separate():
    result, *_ = run(
        [CELL, FINAL + "wrong", FINAL + WRONG, FINAL + GOOD],
        [OK, OK],
        payload=STRICT,
        agent_mode="codeblock",
    )
    assert result["format_corrections"] == result["evidence_corrections"] == 1
    assert result["verification"] == "execution_matched"
    assert result["steps"] == 4


def test_matching_does_not_prove_the_calculation():
    # Both say 10, though the real sample's gap would be 9.
    result, *_ = run(
        [CELL, FINAL + WRONG],
        [OK, {**OK, "stdout": WRONG}],
        payload=STRICT,
        agent_mode="codeblock",
    )
    assert result["verification"] == "execution_matched"
    assert result["answers"]["gap"] == "10"


def test_ordinary_format_changes_and_newer_results():
    result, *_ = run(
        [CELL, FINAL + GOOD, CELL, FINAL + GOOD],
        [OK, {**OK, "stdout": WRONG}, OK],
        payload=STRICT,
        agent_mode="codeblock",
    )
    assert result["evidence_step"] == 3
    assert result["trace"][1]["status"] == "evidence_mismatch"
    assert field_digest({"n": "09"}) != field_digest({"n": "9"})
    assert field_digest({"n": "9.0"}) != field_digest({"n": "9"})
    assert capture({**OK, "stdout": "@x[[a,b]]"}, "@x[text]") == {
        "stdout_fields_sha256": field_digest({"x": "[a,b]"})
    }


@pytest.mark.parametrize("fmt", [None, "", "integer", "@gap[x] @gap[y]"])
def test_require_evidence_validated_by_schema_and_direct_runtime(fmt):
    with pytest.raises(ValidationError):
        Job(question="sum", format=fmt, require_evidence=True)
    with pytest.raises(ValueError, match="require_evidence"):
        run([], [], payload={"format": fmt, "require_evidence": True})


def test_replay_digest_ignores_timing_but_detects_data_drift():
    first = replay_digest({**OK, "generation": 1, "duration_ms": 32})
    assert first == replay_digest({**OK, "generation": 2, "duration_ms": 7})
    assert first != replay_digest({**OK, "stdout": WRONG})
    assert first != replay_digest({**OK, "truncated": True})


def test_tool_calls_also_reject_nonfinite_output():
    result, *_ = run(
        [scripted_call("print(result)"), GOOD],
        [OK, {**OK, "stdout": "@region[East] @gap[NaN]"}],
        payload=STRICT,
        agent_mode="tools",
    )
    assert result["error"] == "unresolved_review"
    assert result["trace"][0]["evidence_reason"] == "review_issue"


def test_preview_restart_without_generation_update_is_not_usable():
    raw, llm, *_ = run([], [{**OK, "kernel_restarted": True}], payload=STRICT)
    assert raw["error"] == "preview_failed" and not llm.calls
