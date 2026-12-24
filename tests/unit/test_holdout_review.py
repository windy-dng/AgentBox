"""Synthetic examples for secondary checks. Never depend on actual model scores."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import holdout_review as review  # noqa: E402


def test_launcher_preserves_cause_without_logging_data():
    from run_dabench import failure_sites

    try:
        try:
            raise TimeoutError("sensitive contents")
        except TimeoutError as cause:
            raise PermissionError("sensitive path") from cause
    except PermissionError as exc:
        log = failure_sites(exc)
    assert [line.split()[0] for line in log] == ["PermissionError", "TimeoutError"]
    assert "sensitive" not in str(log)


def test_owned_directory_cleanup_retries_without_masking_original(tmp_path, monkeypatch):
    import local_model

    real_cleanup = local_model.tempfile.TemporaryDirectory.cleanup
    attempts = []

    def busy_once(directory):
        attempts.append(directory.name)
        if len(attempts) == 1:
            raise PermissionError("folder in use")
        return real_cleanup(directory)

    with monkeypatch.context() as scoped:
        scoped.setattr(local_model.tempfile.TemporaryDirectory, "cleanup", busy_once)
        with pytest.raises(TimeoutError):
            with local_model.inference_directory(tmp_path) as path:
                assert Path(path).parent == tmp_path
                raise TimeoutError
    assert attempts == [path, path]
    assert not Path(path).exists()


def test_split_partitions_only_held_out_ids():
    q = {i: {"file_name": f"{i % 2}.csv"} for i in range(4)}
    assert review.partition({"tune": [2], "test": [3, 0, 1]}, q) == ([0], [3, 1])
    with pytest.raises(ValueError, match="Overlapping"):
        review.partition({"tune": [2], "test": [2, 0]}, q)


def test_paired_counts_direction():
    a = dict(enumerate([True, False, True, True, False]))
    b = dict(enumerate([False, True, False, True, False]))
    assert review.paired(a, b, list(a)) == (2, 1, 1, 1)
    assert review.paired(b, a, list(a)) == (1, 2, 1, 1)


def test_resampling_keeps_whole_table_paired():
    a = {1: True, 2: False, 3: True}
    b = {1: False, 2: True, 3: False}
    q = {i: {"file_name": "a" if i < 3 else "b"} for i in a}
    assert review.sensitivity(a, b, [1, 2], q) == (0, 0)
    assert review.sensitivity(a, b, [1, 2, 3], q) == (0, 100)
    with pytest.raises(ValueError, match="Empty"):
        review.sensitivity(a, b, [], q)


def test_independent_diagnostic_needs_all_years_and_handles_quotes():
    expected = {"average_damage": ["1.50", "4.20"], "p_value": "0.8463", "label": "No"}
    answer = '@average_damage[1.5,4.20] @p_value[0.8448] @label["No"]'
    options = {"p_value": ["0.8448"]}
    assert review.field_issues(answer, expected, options) == []
    assert review.field_issues(answer, expected, {}) == ["p_value"]
    assert review.field_issues(answer.replace(",4.20", ""), expected, options) == [
        "年均值匹配 1/2，返回 1 项"
    ]
    assert review.field_issues(answer.replace("1.5", "1.4"), expected, options) == [
        "年均值匹配 1/2，返回 2 项"
    ]
    assert review.field_issues(answer + " @label[Yes]", expected, options) == ["重复字段"]


def test_plan_and_config_are_required(tmp_path, monkeypatch):
    old = tmp_path / "original.json"
    monkeypatch.setattr(review, "PLAN", old)
    with pytest.raises(ValueError, match="Missing"):
        review.check_freeze({}, [])
    old.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        review.check_freeze({}, [])
    spec = {"groups": [{}]}
    frozen = dict(
        tune_batch=review.TUNE,
        protocols=spec,
        environment={},
        source={},
        expected_configuration_sha256=["expected"],
    )
    old.write_text(json.dumps(frozen), encoding="utf8")
    monkeypatch.setattr(review, "PLAN_SHA", hashlib.sha256(old.read_bytes()).hexdigest())
    info = dict(plan=spec, environment={}, source={}, runs=[tmp_path.name], status="running")
    review.check_freeze(info, [])
    info["status"] = "completed"
    with pytest.raises(ValueError, match="differs"):
        review.check_freeze(info, [])
    cfg = tmp_path / "frozen.json"
    cfg.write_text('{"configuration_sha256":"expected"}', encoding="utf8")
    review.check_freeze(info, [(tmp_path, [])])
    with pytest.raises(ValueError, match="differs"):
        review.check_freeze(dict(info, source={"new": 1}), [(tmp_path, [])])
    cfg.write_text('{"configuration_sha256":"different"}', encoding="utf8")
    with pytest.raises(ValueError, match="differs"):
        review.check_freeze(info, [(tmp_path, [])])
