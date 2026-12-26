"""Synthetic files under pytest's temporary directory only. No inference or network."""

import asyncio
import hashlib
import json
from argparse import Namespace

import pytest

from agentbox.eval import runner
from agentbox.eval.evidence import digest, input_hash, read_metadata, verified_rows, verify_run
from agentbox.eval.report import report
from agentbox.eval.scorer import score, summary
from agentbox.eval.splits import freeze


@pytest.fixture
def evidence(tmp_path):
    data = tmp_path / "data"
    tables = data / "da-dev-tables"
    tables.mkdir(parents=True)
    table = b"n\n3\n7\n"
    (tables / "test.csv").write_bytes(table)
    questions = {
        i: {
            "id": i,
            "question": "sum n",
            "constraints": "",
            "format": "@n[value]",
            "file_name": "test.csv",
            "level": "test",
            "concepts": [],
        }
        for i in range(52)
    }
    labels = {i: [["n", "10"]] for i in questions}
    for name, rows in (
        ("questions", list(questions.values())),
        ("labels", [{"id": i, "common_answers": labels[i]} for i in questions]),
    ):
        (data / f"da-dev-{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
        )
    files = {
        f.relative_to(data).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in data.rglob("*")
        if f.is_file()
    }
    runner.write(data / "manifest.json", {"sha256": files})
    split = freeze(
        data, list(questions), hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    )
    folder = tmp_path / "results/eval/20261213T000000.000000Z"
    folder.mkdir(parents=True)
    cfg = {
        "ids": split["test"],
        "manifest": split["manifest_sha256"],
        "split": "test",
        "seed": split["seed"],
        "llm_model": "unit-test-fixture",
        "prompt_version": "fixture",
        "max_steps": 4,
        "context_strategy": "structured",
        "error_feedback": True,
    }
    meta = dict(
        run_id=folder.name,
        config=cfg,
        configuration_sha256=digest(cfg),
        official_test=False,
        full_holdout=True,
    )
    runner.write(folder / "frozen.json", meta)
    rows = []
    for i in cfg["ids"]:
        trace = dict(
            id=i,
            run_id=folder.name,
            configuration_sha256=digest(cfg),
            input_sha256=input_hash(questions[i], table),
            steps=[{"usage": {}}],
            events=[{"type": "answer", "data": {"answer": "@n[10]"}}],
        )
        path = folder / f"trace_{i}.json"
        runner.write(path, trace)
        row = dict(
            id=i,
            model=cfg["llm_model"],
            prompt_version="fixture",
            status="succeeded",
            error=None,
            answer="@n[10]",
            elapsed=1,
            steps=1,
            usage_complete=False,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            execution_errors=0,
            format_corrections=0,
            timeouts=0,
            kernel_restarts=0,
            trace_path=path.name,
            trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            **score("@n[10]", labels[i]),
        )
        rows.append(row)
    (folder / "per_question.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    runner.write(folder / "summary.json", {**meta, **summary(rows)})
    return folder, split, questions, labels, data


def test_report_checks_inputs_and_missing_usage(evidence):
    folder, split, q, labels, data = evidence
    result = verify_run(*evidence)
    assert result["n"] == 2 and result["mean_tokens"]["prompt_tokens"] is None
    text = report(folder.parent, data)
    assert "unit-test-fixture" in text and "TBD" in text
    assert "TBD" in report(data / "empty")


@pytest.mark.parametrize(
    "change",
    [
        "shuffle",
        "wrong_score",
        "different_trace",
        "usage",
        "summary",
        "config",
        "scripted",
        "terminal",
    ],
)
def test_refuse_mismatched_results(evidence, change):
    folder, split, q, labels, data = evidence
    file = folder / "per_question.jsonl"
    rows = [json.loads(r) for r in file.read_text("utf8").splitlines()]
    if change == "shuffle":
        rows.reverse()
    if change == "wrong_score":
        rows[0]["correct"] = False
    if change == "different_trace":
        path = folder / rows[0]["trace_path"]
        path.write_bytes((folder / rows[1]["trace_path"]).read_bytes())
        rows[0]["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if change == "usage":
        rows[0]["usage_complete"] = True
    if change == "summary":
        result = json.loads((folder / "summary.json").read_text("utf8"))
        runner.write(folder / "summary.json", {**result, "abq": 0})
    if change == "config":
        cfg = json.loads((folder / "frozen.json").read_text("utf8"))
        cfg["config"]["max_steps"] += 1
        runner.write(folder / "frozen.json", cfg)
    if change == "scripted":
        rows[0]["scripted"] = True
    if change == "terminal":
        rows[0]["answer"] = "@n[10.0]"
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    with pytest.raises(ValueError):
        verify_run(*evidence)


def test_resume_allows_only_valid_prefix(evidence):
    folder, split, q, labels, data = evidence
    meta = read_metadata(folder, split)
    file = folder / "per_question.jsonl"
    rows = file.read_text("utf8").splitlines()
    file.write_text(rows[0] + "\n", encoding="utf8")
    assert len(verified_rows(folder, meta, q, labels, data, partial=True)) == 1
    with pytest.raises(ValueError):
        verified_rows(folder, meta, q, labels, data)
    file.write_text(rows[1] + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        verified_rows(folder, meta, q, labels, data, partial=True)


def test_dry_plan_and_variant(evidence, monkeypatch, tmp_path):
    *_, data = evidence
    assert runner.configured(3).error_feedback is False
    assert runner.configured(4).max_steps == 5
    with pytest.raises(ValueError):
        runner.configured(-1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "OpenAICompatClient", lambda *_: pytest.fail("must stay offline"))
    args = Namespace(
        data=data,
        split="tune",
        limit=5,
        variant=None,
        run_local=False,
        url="http://127.0.0.1:8000",
        resume=None,
    )
    asyncio.run(runner.run(args))
    args.resume = "../escape"
    with pytest.raises(ValueError):
        asyncio.run(runner.run(args))


@pytest.mark.parametrize(
    "alter", ["unchanged", "label", "digest", "reorder", "truncated", "counter"]
)
def test_execution_proof_is_bound_to_observation_and_answer(alter):
    from agentbox.agent.execution_evidence import field_digest
    from agentbox.eval.evidence import _check_execution_evidence

    observation = {
        "step": 1,
        "status": "ok",
        "stdout_fields_sha256": field_digest({"n": "10"}),
        "observation": "shortened",
        "truncated": False,
    }
    row = {
        "status": "succeeded",
        "verification": "execution_matched",
        "answer": "@n[10]",
        "evidence_step": 1,
        "answers": {"n": "10"},
        "evidence_corrections": 0,
    }
    trace = {
        "steps": [observation, {"status": "final", "step": 2}],
        "events": [
            {"type": "observation", "data": observation.copy()},
            {"type": "answer", "data": row.copy()},
        ],
    }
    if alter == "unchanged":
        _check_execution_evidence(row, trace, {"format": "@n[integer]"}, True)
        return
    if alter == "label":
        row["verification"] = "format_checked_only"
    if alter == "digest":
        observation["stdout_fields_sha256"] = field_digest({"n": "11"})
    if alter == "reorder":
        trace["events"][0]["data"]["step"] = 2
    if alter == "truncated":
        trace["events"][0]["data"]["truncated"] = True
    if alter == "counter":
        row["evidence_corrections"] = 1
    with pytest.raises(ValueError):
        _check_execution_evidence(row, trace, {"format": "@n[integer]"}, True)


def test_interrupted_runner_resumes_after_last_committed_question(evidence, monkeypatch, tmp_path):
    """Run the real loop with in-memory transports and exclusively synthetic questions."""
    from types import SimpleNamespace

    from agentbox.agent.llm_client import LLMResponse
    from agentbox.config import Settings

    folder, split, q, labels, data = evidence
    monkeypatch.chdir(tmp_path)
    calls = []

    class LocalTransport:
        def __init__(self, cfg):
            self.model = cfg.llm_model

        async def chat(self, messages, tools):
            calls.append(messages)
            if len(calls) == 2:
                raise TimeoutError("simulated interruption")
            return LLMResponse(content="@n[10]")

        async def aclose(self):
            pass

    class FixtureSession:
        session_id = "fixture"
        generation = 1

        def __init__(self, url):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def create_session(self):
            pass

        async def upload(self, path, data):
            assert path == "data/test.csv" and data == b"n\n3\n7\n"

        async def execute(self, cell, timeout_s):
            return {"status": "ok", "generation": 1, "stdout": "n: 3 7"}

    monkeypatch.setattr(runner, "AsyncAgentBox", FixtureSession)
    monkeypatch.setattr(runner, "OpenAICompatClient", LocalTransport)
    monkeypatch.setattr(runner, "os", SimpleNamespace(getenv=lambda _: True, getpid=lambda: 0))
    monkeypatch.setattr(
        runner,
        "configured",
        lambda _: Settings(
            llm_model="offline-test-only", scripted=False, llm_base_url="http://localhost:1234/v1"
        ),
    )
    name = "20261213T010101.000000Z"
    monkeypatch.setattr(runner, "stamp", lambda: name)
    args = Namespace(
        data=data,
        split="tune",
        limit=2,
        variant=None,
        run_local=True,
        url="http://127.0.0.1:8000",
        resume=None,
    )
    run = folder.parent / name
    with pytest.raises(TimeoutError):
        asyncio.run(runner.run(args))
    assert not (run / "summary.json").exists() and not (run / ".running").exists()
    args.resume = name
    args.limit = 1
    with pytest.raises(ValueError, match="Configuration"):
        asyncio.run(runner.run(args))
    args.limit = 2
    asyncio.run(runner.run(args))
    assert len(calls) == 3
    result = verify_run(run, split, q, labels, data)
    assert result["n"] == 2 and not result["full_holdout"]
    with pytest.raises(ValueError, match="already complete"):
        asyncio.run(runner.run(args))
