"""Only scripted model replies and fixed observations. No model, shell or Docker calls."""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agentbox.agent.answer import parse_answers, validated_answer
from agentbox.agent.codeact import CodeAct, parse_action
from agentbox.agent.context import ContextStrategy, observation, truncate, variables_delta
from agentbox.agent.llm_client import LLMResponse, ScriptedLLM, scripted_call, validate_endpoint
from agentbox.agent.prompts import _agentbox_preview, preview_code
from agentbox.config import Settings


class SequenceSession:
    session_id = "fixture"
    generation = 3

    def __init__(self, *results: dict) -> None:
        self.results = iter(results)
        self.codes: list[str] = []

    async def execute(self, code: str, timeout_s: float | None = None) -> dict:
        self.codes.append(code)
        return {"duration_ms": 5, "generation": 3, **next(self.results)}

    async def inspect_vars(self) -> dict:
        return {"df": {"shape": [2, 3]}}


def run(
    replies: list, outcomes: list[dict], *, payload: dict | None = None, **settings: Any
) -> tuple:
    model = ScriptedLLM(replies)
    session = SequenceSession(*outcomes)
    states: list[dict] = []
    events: list[str] = []

    async def emit(kind: str, data: dict) -> None:
        events.append(kind)

    async def ckpt(state: dict) -> None:
        states.append(json.loads(json.dumps(state)))

    result = asyncio.run(
        CodeAct(Settings(**settings), model).run(
            session, {"question": "sample", **(payload or {})}, emit=emit, checkpoint=ckpt
        )
    )
    return result, model, session, states, events


def test_feedback_and_checkpoints() -> None:
    bad = {
        "status": "error",
        "error": {
            "ename": "KeyError",
            "evalue": "label",
            "traceback": ["Cell In[1]", "Cell In[2]", "Cell In[3]"],
        },
    }
    ok = {
        "status": "ok",
        "stdout": "8",
        "outputs": [{"type": "image/png", "path": "/workspace/outputs/image.png"}],
    }
    res, llm, session, states, events = run(
        [
            scripted_call("df['label']", "first"),
            scripted_call("df['count']", "second"),
            "@total[8]",
        ],
        [bad, ok],
        payload={"format": "@total[value]"},
    )
    assert res["status"] == "succeeded" and res["execution_errors"] == 1
    assert res["verification"] == "format_checked_only" and not res["usage_complete"]
    assert res["answers"] == {"total": "8"} and res["outputs"] == ok["outputs"]
    msg = llm.calls[1]["messages"][-1]
    assert msg["role"] == "tool" and msg["tool_call_id"] == "first"
    assert "Cell In[1]" not in msg["content"] and "Cell In[2]" in msg["content"]
    assert "KeyError" in msg["content"] and "shape" in msg["content"]
    assert "image saved: outputs/image.png" in llm.calls[2]["messages"][-1]["content"]
    assert "shape" not in llm.calls[2]["messages"][-1]["content"]
    assert states[-1]["codes"] == session.codes and states[-1]["code_statuses"] == ["error", "ok"]
    assert states[-1]["final"] == res
    assert events == [
        "step",
        "code",
        "observation",
        "step",
        "code",
        "observation",
        "step",
        "answer",
    ]
    for state in [states[-2], states[-1]]:
        retry = ScriptedLLM(["@total[8]"])
        resumed = asyncio.run(
            CodeAct(Settings(), retry).run(session, {"format": "@total[value]"}, resume=state)
        )
        assert resumed == res
        assert len(retry.calls) == int(state["final"] is None)


def test_error_feedback_off() -> None:
    res, llm, *_ = run(
        [scripted_call("bad"), "no data"],
        [{"status": "error", "stderr": "hidden", "error": {"ename": "KeyError"}}],
        error_feedback=False,
    )
    assert llm.calls[1]["messages"][-1]["content"] == "执行失败"
    assert res["verification"] == "unverified"


def test_codeblock_wrapping() -> None:
    fenced = "\x60\x60\x60python\nprint(8)\n\x60\x60\x60"
    res, llm, session, *_ = run(
        [fenced, "FINAL ANSWER: 8"], [{"status": "ok", "stdout": "8"}], agent_mode="codeblock"
    )
    assert res["answer"] == "8" and session.codes == ["print(8)\n"]
    assert llm.calls[0]["tools"] is None
    for invalid in [fenced + "\n" + fenced, "FINAL ANSWER: " + fenced, "not final"]:
        with pytest.raises(ValueError):
            parse_action(LLMResponse(content=invalid), "codeblock")


def test_refuse_unknown_tool() -> None:
    call = scripted_call("print(8)")
    call.tool_calls[0]["function"]["name"] = "unknown"
    res, _, session, *_ = run([call], [])
    assert res["error"] == "invalid_action" and not session.codes


def test_stop_guards() -> None:
    call = scripted_call("print(1)")
    ok = {"status": "ok"}
    res, _, session, *_ = run([call, call], [ok, ok], max_steps=2)
    assert res["steps"] == 2 and res["error"] == "max_steps"
    res, _, session, *_ = run([call, call, call], [ok, ok])
    assert res["error"] == "repeat_limit" and len(session.codes) == 2
    call.usage = {"prompt_tokens": 5, "completion_tokens": 12}
    res, _, session, *_ = run([call], [], token_budget=10)
    assert res["error"] == "token_budget" and not session.codes
    assert res["usage"] == call.usage and res["usage_complete"]


def test_format_correction() -> None:
    res, *_ = run(["wrong", "@x[3]"], [], payload={"format": "@x[value]"})
    assert res["status"] == "succeeded" and res["format_corrections"] == 1
    res, *_ = run(["@y[3]", "@x[]"], [], payload={"format": "@x[value]"})
    assert res["status"] == "failed" and res["error"] == "invalid_format" and res["steps"] == 2


@pytest.mark.parametrize("value", ["@x[1]@x[2]", "@a[3", "@a[]", "@a[ ]", "@b[12] extra", ""])
def test_bad_fields(value: str) -> None:
    with pytest.raises(ValueError):
        parse_answers(value)


def test_brackets() -> None:
    assert validated_answer("@x[[1,2]]\n@y[2.4]", "@x[list] @y[float]") == {
        "x": "[1,2]",
        "y": "2.4",
    }


def test_observations() -> None:
    assert truncate("abcdefgh", 2, 2) == "ab[... 4 chars omitted ...]gh"
    assert truncate("abcdefgh", 0, 0) == "[... 8 chars omitted ...]"
    assert variables_delta({"a": 1, "b": 2}, {"b": 2, "c": None}) == {
        "a": {"deleted": True},
        "c": None,
    }
    assert "abcdef" in observation(
        {"status": "ok", "stdout": "abcdef"}, ContextStrategy.FULL, feedback=True, head=1, tail=1
    )
    assert "omitted" in observation(
        {"status": "ok", "stdout": "abcdef"},
        ContextStrategy.TRUNCATE,
        feedback=True,
        head=1,
        tail=1,
    )


def test_model_endpoint_guard() -> None:
    validate_endpoint("http://127.0.0.1/v1", False)
    validate_endpoint("http://[::1]/v1", False)
    for ep in [
        "https://example.org",
        "file:///foo",
        "https://127.0.0.1@example.org",
        "http://localhost.example.org",
    ]:
        with pytest.raises(ValueError):
            validate_endpoint(ep, False)


def test_preview_enters_context() -> None:
    res, llm, session, states, _ = run(
        ["summary"], [{"status": "ok", "stdout": "shape=[1, 5]"}], payload={"files": ["a.xlsx"]}
    )
    assert (
        res["status"] == "succeeded" and "shape=[1, 5]" in llm.calls[0]["messages"][-1]["content"]
    )
    assert states[0]["codes"] == session.codes and "read_excel" in session.codes[0]
    res, llm, *_ = run([], [{"status": "error"}], payload={"files": ["a.csv"]})
    assert res["error"] == "preview_failed" and not llm.calls
    for invalid in ["../a.csv", "foo.csv.exe", "C:\\one.csv", "https://foo/x.csv"]:
        with pytest.raises(ValueError):
            preview_code([invalid])


@pytest.mark.parametrize(
    ("status", "generation", "error"),
    [
        ("ok", 4, "kernel_restarted"),
        ("kernel_died", 3, "kernel_restarted"),
        ("interrupted", 3, "interrupted"),
    ],
)
def test_lost_state(status: str, generation: int, error: str) -> None:
    res, *_ = run([scripted_call("action")], [{"status": status, "generation": generation}])
    assert res["error"] == error and res["kernel_restarts"] == int(error == "kernel_restarted")


def test_fixed_csv_excel_previews(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use only authored local test data; exercise the same preview function as inside the kernel."""
    import pandas as pd

    # Keep both the fixtures and openpyxl's scratch files outside the source tree.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    frame = pd.DataFrame({"label": ["abc"] * 9, "v": range(9)})
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame.to_excel(tmp_path / "data.xlsx", index=False, engine="openpyxl")
    files = ["data.csv", "data.xlsx"]
    compile(preview_code(files), "<preview>", "exec")
    _agentbox_preview(files, str(tmp_path) + "/")
    preview = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert [r["file"] for r in preview] == files
    for row in preview:
        assert row["shape"] == [9, 2] and len(row["sample"]) == 5 and row["dtypes"]["v"] == "int64"
