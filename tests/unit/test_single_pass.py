import asyncio

import pytest

from agentbox.agent.llm_client import LLMResponse, ScriptedLLM
from agentbox.config import Settings
from agentbox.eval.single_pass import single_pass

CELL = '\x60\x60\x60python\nprint("@n[3]")\n\x60\x60\x60'


def run(result: dict, reply: str = CELL, budget: int = 500, preview: str = "ok") -> tuple:
    codes = []
    events = []

    class Session:
        session_id = "test"
        generation = 1

        async def execute(self, code: str, timeout_s: float | None = None) -> dict:
            codes.append(code)
            if len(codes) == 1:
                return {"status": preview, "stdout": "preview @n[999]"}
            return {"status": "ok", **result}

    model = ScriptedLLM(
        [LLMResponse(content=reply, usage={"prompt_tokens": 21, "completion_tokens": 6})]
    )

    async def emit(kind: str, data: dict) -> None:
        events.append(kind)

    cfg = Settings(agent_mode="codeblock", token_budget=budget)
    raw = asyncio.run(
        single_pass(
            cfg,
            model,
            Session(),
            {"question": "count", "format": "@n[value]", "files": ["test.csv"]},
            emit=emit,
        )
    )
    return raw, model.calls, codes, events


def test_printed_answer_only() -> None:
    raw, calls, codes, events = run({"stdout": "@n[3]\n", "stderr": "@n[7]"})
    assert raw["answer"] == "@n[3]" and raw["answers"] == {"n": "3"}
    assert len(calls) == raw["steps"] == 1 and len(codes) == 2
    assert "preview" in calls[0]["messages"][1]["content"]
    assert raw["usage_complete"] and raw["usage"]["prompt_tokens"] == 21
    assert events == ["preview", "step", "code", "observation", "answer"]


@pytest.mark.parametrize(
    "change",
    [
        {"status": "timeout"},
        {"status": "error"},
        {"generation": 2},
        {"truncated": True},
        {"stdout": "@wrong[4]"},
        {"stdout": "@n[4] @n[5]"},
        {"stdout": "", "result": "@n[8]"},
    ],
)
def test_no_second_chance(change: dict) -> None:
    raw, calls, codes, events = run({"stdout": "@n[3]", **change})
    assert raw["status"] == "failed" and not raw["answer"] and events[-1] == "error"
    assert len(calls) == 1 and len(codes) == 2 and raw["format_corrections"] == 0


@pytest.mark.parametrize(
    ("opts", "error"),
    [
        ({"reply": "FINAL ANSWER: @n[3]"}, "invalid_action"),
        ({"reply": CELL + "\n" + CELL}, "invalid_action"),
        ({"budget": 5}, "token_budget"),
        ({"preview": "error"}, "preview_failed"),
    ],
)
def test_no_action(opts: dict, error: str) -> None:
    raw, calls, codes, _ = run({}, **opts)
    assert raw["error"] == error and len(codes) == 1
    assert len(calls) == int(error != "preview_failed")
