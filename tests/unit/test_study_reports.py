"""Report regressions use only temporary synthetic evidence."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from feedback_pairs import compare  # noqa: E402
from package_study import package  # noqa: E402
from study_report import prefix, ratio, recovery  # noqa: E402


def test_no_denominator_is_not_zero_percent():
    assert ratio(0, 0) == "无样本" and ratio(0, 3) == "0/3"
    rows = [
        {"id": 1, "execution_errors": 3, "correct": True},
        {"id": 2, "execution_errors": 0, "correct": True},
        {"id": 3, "execution_errors": 1, "correct": False},
    ]
    assert recovery(rows) == ([1, 3], [1])


def test_compare_only_same_first_code_and_first_execution_error(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for path in [a, b]:
        path.mkdir()
        for i in range(4):
            step = dict(
                status="ok" if i == 3 and path == b else "error",
                code="print(x)" if i != 2 or path == a else "print(y)",
                observation='{"ename": "NameError"}' if path == a else "执行失败",
            )
            result = dict(correct=path == a and i == 0, error=None if path == a else "repeat_limit")
            (path / f"trace_{i}.json").write_text(
                json.dumps(dict(steps=[step], question_result=result)), encoding="utf8"
            )
    pairs, identical, changed = compare(a, b, [0, 1, 2, 3])
    assert identical == 3 and changed == [2]
    assert [r["id"] for r in pairs] == [0, 1]
    assert pairs[0]["reason"] == "NameError"
    assert pairs[0]["base"] == "答对" and pairs[1]["base"] == "返回值不符"
    assert all(t["other"] == "repeat_limit" for t in pairs)
    with pytest.raises(ValueError, match="feedback"):
        compare(a, a, [0])


def test_reports_refuse_path_input(monkeypatch):
    monkeypatch.chdir(Path.cwd())
    for entry in (prefix, package):
        with pytest.raises(ValueError):
            entry("../../private")
