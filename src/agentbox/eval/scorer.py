"""Official field extraction and tolerance. Missing responses stay in denominators."""

import re
from statistics import mean
from typing import Any


def equal(a: str | None, b: str) -> bool:
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (ValueError, TypeError, OverflowError):
        return False


def score(answer: str, gold: list[list[str]]) -> dict[str, Any]:
    expected = dict(gold)
    if not expected:
        raise ValueError("missing labels")
    predicted = dict(re.findall(r"@(\w+)\[(.*?)\]", answer or ""))
    matches = {name: equal(predicted.get(name), value) for name, value in expected.items()}
    return {
        "correct": all(matches.values()),
        "sub_correct": sum(matches.values()),
        "sub_total": len(matches),
        "fields": matches,
    }


def summary(rows: list[dict]) -> dict:
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate rows")
    errored = [r for r in rows if r["execution_errors"]]
    complete = all(r["usage_complete"] for r in rows)
    totals = {
        k: mean(r["usage"][k] for r in rows) if complete else None
        for k in ("prompt_tokens", "completion_tokens")
    }
    return dict(
        n=len(rows),
        abq=mean(r["correct"] for r in rows),
        sub_accuracy=sum(r["sub_correct"] for r in rows) / sum(r["sub_total"] for r in rows),
        mean_steps=mean(r["steps"] for r in rows),
        mean_seconds=mean(r["elapsed"] for r in rows),
        mean_tokens=totals,
        error_cases=len(errored),
        recovery=mean(r["correct"] for r in errored) if errored else None,
        format_fix_rate=mean(bool(r["format_corrections"]) for r in rows),
        timeout_questions=sum(bool(r["timeouts"]) for r in rows),
        kernel_restarts=sum(r["kernel_restarts"] for r in rows),
        max_steps_rate=mean(r["error"] == "max_steps" for r in rows),
        failed=sum(r["status"] != "succeeded" for r in rows),
    )
