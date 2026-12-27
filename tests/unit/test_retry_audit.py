"""A review hint is not an assertion that a line was executed."""

from __future__ import annotations

import json

import pytest

from examples.retry_audit import repeated_updates

LINE = "df['private'] = df['private'].astype('int64') // 10**9"


def steps(first: str, second: str) -> list[dict]:
    return [
        dict(step=2, generation=7, status="error", code=first),
        dict(step=3, generation=7, status="ok", code=second),
    ]


def test_risky_operation_has_positions_but_no_labels_or_generated_code():
    trace = steps("df = load_data()\n" + LINE + "\nfail()", "# retry\n" + LINE + "  # scaled")
    hints = repeated_updates(trace)
    assert hints == [
        dict(failed_step=2, retry_step=3, failed_line=2, retry_line=2, operation="FloorDiv")
    ]
    assert "private" not in json.dumps(hints)
    assert len(repeated_updates(steps(LINE, "df['other'] = 0\n" + LINE))) == 1
    assert not repeated_updates(steps(LINE, "df = load_data()\n" + LINE))
    assert not repeated_updates(steps(LINE, "df['private'] = original\n" + LINE))


@pytest.mark.parametrize("op", ["/=", "*=", "+=", "-=", "//="])
def test_augmented_arithmetic_is_detected_without_evaluation(op):
    line = f"df['x'] {op} 2"
    assert repeated_updates(steps(line, line))
    assert not repeated_updates(steps(line, line + "0"))


def test_discard_unexecuted_attempts_different_generations_and_successes():
    for change in ({"status": "repeat_limit"}, {"step": 4}, {"restarted": True}, {"generation": 8}):
        old, retry = steps(LINE, LINE)
        assert not repeated_updates([old, {**retry, **change}])
    assert not repeated_updates([{**old, "status": "ok"}, retry])
    for other in (
        "df['private'] = df['x'] / 2",
        "df[x] /= 2",
        "df['private'] = 2",
        "if True:\n    " + LINE,
        "x" * 65537,
        "df[",
        "df['x'] /= fn()",
    ):
        assert not repeated_updates(steps(other, other))
