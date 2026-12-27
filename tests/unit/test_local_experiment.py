"""Test model transport and experiment orchestration without generating or executing code."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
import test_eval_evidence as fixtures
from test_agent import run as run_turns

from agentbox.agent.llm_client import LLMResponse
from agentbox.agent.ollama import LOCAL_MODEL, OPTIONS, LocalOllama
from agentbox.eval import runner
from agentbox.eval.embedded import Embedded
from agentbox.eval.paired import paired_report

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import run_dabench as launcher  # noqa: E402

evidence = fixtures.evidence

CELL = '\x60\x60\x60python\nprint("@n[10]")\n\x60\x60\x60'


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:1234",
        "http://localhost:8000",
        "http://127.0.0.1:0",
        "http://127.0.0.1:1234/path",
        "http://user@127.0.0.1:1234",
        "http://127.0.0.1:1?x=1",
        "http://192.0.2.1:11434",
    ],
)
def test_local_ollama_rejects_redirectable_addresses(url: str) -> None:
    with pytest.raises(ValueError):
        LocalOllama(url)


def test_verified_identity_and_real_usage_fields() -> None:
    requests = []

    def transport(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        assert "authorization" not in request.headers
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": LOCAL_MODEL, "digest": "a" * 64}]})
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert (
            body["stream"] is False and body["options"] == OPTIONS and body["model"] == LOCAL_MODEL
        )
        return httpx.Response(
            200,
            json={
                "model": LOCAL_MODEL,
                "done": True,
                "message": {"role": "assistant", "content": CELL},
                "prompt_eval_count": 13,
                "eval_count": 8,
            },
        )

    async def run():
        client = LocalOllama("http://127.0.0.1:11434")
        await client.aclose()
        client.http = httpx.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(transport)
        )
        try:
            with pytest.raises(ValueError):
                await client.chat([])
            assert (await client.identity())["digest"] == "a" * 64
            with pytest.raises(ValueError):
                await client.chat([], tools=[{}])
            reply = await client.chat([{"role": "user", "content": "fixture"}])
            assert reply.usage == {"prompt_tokens": 13, "completion_tokens": 8}
            assert client.completed == client.attempts == 1
        finally:
            await client.aclose()

    asyncio.run(run())
    assert requests == ["/api/version", "/api/tags", "/api/chat"]


def test_first_action_has_no_guess_and_next_turn_has_format():
    result, model, *_ = run_turns(
        [CELL, "FINAL ANSWER: @n[10]"],
        [{"status": "ok"}, {"status": "ok", "stdout": "@n[10]"}],
        payload={"files": ["n.csv"], "format": "@n[value]"},
        agent_mode="codeblock",
    )
    assert result["answer"] == "@n[10]"
    assert "FINAL ANSWER:" not in model.calls[0]["messages"][0]["content"]
    assert "FINAL ANSWER:" in model.calls[1]["messages"][0]["content"]


def test_evidence_matrix_uses_only_tune_and_changes_one_option(evidence, monkeypatch):
    _, split, _, _, data = evidence
    monkeypatch.setattr(launcher, "DATA", data)
    spec, _ = launcher.plan("evidence")
    assert spec["ids"] == split["tune"] and spec["split"] == "tune"
    first, second = spec["groups"]
    assert first["require_evidence"] is False and second["require_evidence"] is True
    assert first | {"require_evidence": True} == second


@pytest.mark.parametrize(
    "replies,error",
    [
        (["FINAL ANSWER: @n[0]"], "no_successful_execution"),
        ([CELL, "FINAL ANSWER: @n[0]"], "no_successful_execution"),
        ([CELL + "\nFINAL ANSWER: @n[0]"], "invalid_action"),
    ],
)
def test_unexecuted_guess_refused(replies, error):
    result, *_ = run_turns(
        replies,
        [{"status": "ok"}, {"status": "error"}],
        payload={"files": ["n.csv"], "format": "@n[value]"},
        agent_mode="codeblock",
    )
    assert result["error"] == error and result["answer"] == ""


def test_offline_embedded_matrix(evidence, tmp_path, monkeypatch):
    _, split, q, labels, data = evidence
    monkeypatch.setattr(launcher, "DATA", data)
    spec, _ = launcher.plan("pilot")
    monkeypatch.chdir(tmp_path)

    class Model:
        model = LOCAL_MODEL

        async def chat(self, messages, tools):
            assert tools is None
            assert "column_keys" in messages[0]["content"]
            return LLMResponse(
                content=CELL if len(messages) == 2 else "FINAL ANSWER: @n[10]",
                usage={"prompt_tokens": 12, "completion_tokens": 10},
            )

    class Manager:
        closed = 0

        async def create(self, tenant):
            return {"session_id": "fixture", "generation": 1}

        async def upload(self, tenant, sid, path, content):
            assert content == b"n\n3\n7\n"

        async def stream(self, tenant, sid, code, timeout):
            if "preview" in code:
                assert "def column_keys(" in code
            yield {
                "type": "stream",
                "name": "stdout",
                "text": "preview" if "preview" in code else "@n[10]",
            }
            yield {"type": "done", "status": "ok", "generation": 1}

        async def close(self, tenant, sid):
            self.closed += 1

        async def inspect_vars(self, *args):
            return {}

    m = Manager()
    folders = []
    for run_id, v in zip(launcher.identifiers(len(spec["groups"])), spec["groups"], strict=True):
        cfg = launcher.configuration("fixture", "test", v)
        local = Embedded(
            m, Model(), {"source": "synthetic transport in tmp_path"}, cfg, v["protocol"], run_id
        )
        args = launcher.argparse.Namespace(
            data=data,
            split="tune",
            limit=2,
            run_local=True,
            url="http://127.0.0.1:8000",
            resume=None,
        )
        asyncio.run(runner.run(args, local=local))
        dest = launcher.OUT / run_id
        result = launcher.verify_run(dest, split, q, labels, data)
        assert result["mean_steps"] == (1 if v["protocol"] == "single_pass" else 2)
        folders.append(dest)
    assert m.closed == 8
    body = paired_report(folders, data)
    assert "single_pass" in body

    import check_batch as checker

    monkeypatch.setattr(checker, "DATA", data)
    monkeypatch.setattr(checker, "plan", lambda _: (spec, (split, q, labels, data)))
    # The tiny verification fixture uses a two-question tune split, no public references.
    spec.update(ids=spec["ids"][:2], stage="tune")
    folder = launcher.BATCH / launcher.stamp()
    folder.mkdir(parents=True)
    paths = [f.name for f in folders]
    info = dict(
        id=folder.name,
        plan=spec,
        runs=paths,
        binding=launcher.digest(dict(plan=spec, runs=paths)),
        environment=dict(image="fixture", serving={"source": "synthetic transport in tmp_path"}),
        status="completed",
        cleanup="completed",
    )
    runner.write(folder / "batch.json", info)
    runner.publish(folder / "paired.md", body)
    assert "已复核 4 组" in checker.audit_batch(folder.name)
    runner.publish(folder / "paired.md", "changed")
    with pytest.raises(ValueError, match="report changed"):
        checker.audit_batch(folder.name)
