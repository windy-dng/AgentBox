"""Check diagnostic accounting and reporting with deliberately synthetic inputs."""

import asyncio
import copy
import json
import sys
from pathlib import Path

import pytest
from test_agent import SequenceSession

from agentbox.agent.llm_client import LLMResponse, ScriptedLLM
from agentbox.config import Settings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))
import compare_evidence as study  # noqa: E402
import replay_sales as replay  # noqa: E402
import sales_diagnostics as demo  # noqa: E402

GOOD = "@region[East] @first[52] @second[43] @gap[9]"


def simulated_case(scenario: str) -> dict:
    responses = [LLMResponse(content="FINAL ANSWER: " + GOOD)]
    ok = {"status": "ok", "stdout": GOOD}
    outcomes = [{"status": "ok", "stdout": "columns"}]
    if scenario == "calculation_error":
        outcomes.append({**ok, "stdout": GOOD.replace("[9]", "[10]")})
    if scenario != "copy_error":
        responses.insert(0, LLMResponse(content="```python\nprint(values)\n```"))
    outcomes.append(ok)
    llm = ScriptedLLM(responses)
    result = asyncio.run(
        demo.run_case(
            Settings(agent_mode="codeblock"),
            llm,
            SequenceSession(*outcomes),
            demo.sample(),
            scenario,
        )
    )
    assert result["passed"]
    assert result["injected"] == (0 if scenario == "normal" else 2)
    assert result["corrections"] == int(scenario != "normal")
    assert result["model_calls"] == len(llm.calls)
    assert len(result["steps"]) == len(llm.calls) + result["injected"]
    assert all(step["provider_usage"] is None for step in result["steps"][: result["injected"]])
    assert result["checkpoints"][-1]["finished"]
    assert not any("stdout" in point or "session_id" in point for point in result["checkpoints"])
    return result


@pytest.mark.parametrize("scenario", demo.SCENARIOS)
def test_diagnostic_turn_sources(scenario: str) -> None:
    result = simulated_case(scenario)
    replay.verify(result, replay.expected(demo.sample()))


def test_replay_checks_fixture_actions_and_counts():
    report = {
        "complete": True,
        "fixture_sha256": demo.CSV_HASH,
        "model": {"model": "fixture"},
        "prompt_version": "fixture",
        "cases": [simulated_case(s) for s in demo.SCENARIOS],
    }
    data = demo.sample()
    assert replay.expected(data) == {"region": "East", "first": "52", "second": "43", "gap": "9"}
    text = replay.render(report, data.replace(b"\n", b"\r\n"))
    assert "脚本提供 2 次动作，模型实际调用 1 次" in text
    assert "字段依据来自第 3 轮" in text
    with pytest.raises(ValueError):
        replay.render(report, data.replace(b"32", b"31"))
    for attrs, value in (
        (("model_calls",), 3),
        (("steps", 0, "source"), "local_qwen"),
        (("steps", 1, "status"), "final"),
        (("checkpoints", 1, "messages"), 20),
        (("checkpoints", 1, "digests"), 0),
        (("fields", "gap"), "10"),
        (("evidence_step",), 1),
    ):
        modified = copy.deepcopy(report)
        node = modified["cases"][2]
        for name in attrs[:-1]:
            node = node[name]
        node[attrs[-1]] = value
        with pytest.raises(ValueError):
            replay.render(modified, data)


def test_replay_rejects_fields_on_a_failed_case():
    result = simulated_case("copy_error")
    result.update(
        passed=False,
        verification="unverified",
        error="evidence_mismatch",
        fields={},
        evidence_step=None,
    )
    result["steps"][-1]["status"] = "evidence_mismatch"
    replay.verify(result, replay.expected(demo.sample()))
    result["fields"] = {"gap": "10"}
    with pytest.raises(ValueError):
        replay.verify(result, replay.expected(demo.sample()))


def test_demo_does_not_use_modified_local_file(tmp_path, monkeypatch):
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples/sales.csv").write_text("changed", "utf8")
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="unmodified"):
        demo.sample()


@pytest.fixture
def doc() -> dict:
    item = dict(
        matched=True, verification="execution_matched", retry=None, error=None, tokens=200, turns=2
    )
    data = {
        "batch": "fixture",
        "split": "tune",
        "model": "fixture",
        "seed": 0,
        "pairs": [{"auto": item.copy(), "strict": item.copy(), "aligned": True} for _ in range(50)],
    }
    data["pairs"][0]["auto"].update(matched=False)
    data["pairs"][0]["aligned"] = False
    data["pairs"][1]["strict"].update(
        matched=False, verification="unverified", retry="evidence_missing", error="max_steps"
    )
    data["pairs"][2]["auto"].update(verification="format_checked_only")
    data["pairs"][2]["strict"].update(retry="evidence_mismatch", tokens=300, turns=3)
    return data


def test_summary_keeps_failed_and_unmatched_rows(doc):
    stats = study.analyze(doc)
    assert (stats["wins"], stats["losses"], stats["ties"]) == (1, 1, 48)
    assert stats["auto"]["hits"] == stats["strict"]["hits"] == 49
    assert stats["auto"]["checked_misses"] == 1
    assert stats["strict"]["tokens"] == 202
    assert stats["strict"]["failed"] == 1 and stats["strict"]["recovered"] == 1
    assert (stats["both"], stats["neither"]) == (48, 0)
    assert stats["auto"]["format_hits"] == 1
    assert stats["strict"]["failures"] == {"max_steps": 1}
    body = study.render(doc)
    assert "1/2" in body and "失败 `max_steps`" in body
    assert "|不同|1|0|1|" in body and "|一致|49|49|48|" in body
    assert "|3|仅格式，匹配|执行一致，匹配|— / evidence_mismatch|2 / 3|200 / 300|" in body
    for key, value in (
        ("verification", "format_checked_only"),
        ("error", "evidence_missing"),
        ("error", "private traceback"),
        ("retry", "bad"),
        ("tokens", -1),
        ("matched", 1),
    ):
        malformed = copy.deepcopy(doc)
        malformed["pairs"][0]["strict"][key] = value
        with pytest.raises(ValueError):
            study.analyze(malformed)
    doc["pairs"].pop()
    with pytest.raises(ValueError):
        study.analyze(doc)


def test_no_conditional_score_when_no_answers_delivered(doc):
    for pair in doc["pairs"]:
        for mode in study.MODES:
            pair[mode].update(
                matched=False, verification="unverified", retry=None, error="max_steps"
            )
    stats = study.analyze(doc)
    assert stats["both"] == 0 and stats["neither"] == 50
    assert "交付 0 题" in study.render(doc)
    assert "## 逐题对照" not in study.render(doc)


def test_report_read_only_mode(tmp_path, doc, monkeypatch, capsys):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare_evidence.py"])
    monkeypatch.setattr(study, "export", lambda *_: pytest.fail("Unexpected private batch access"))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/evidence-scores.json").write_text(json.dumps(doc), "utf8")
    study.main()
    assert capsys.readouterr().out == study.render(doc)
