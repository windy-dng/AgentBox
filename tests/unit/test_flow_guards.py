"""CodeAct guards at the model, checkpoint, validation and command-line boundaries."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json

import pytest
from pydantic import ValidationError
from test_agent import SequenceSession, run

from agentbox.agent.codeact import CodeAct, State
from agentbox.agent.column_keys import definition
from agentbox.agent.group_sums import GroupSumCheck, reference
from agentbox.agent.llm_client import ScriptedLLM, scripted_call
from agentbox.agent.prompts import PROMPT_VERSION, preview_code
from agentbox.agent.retry_guard import inspect_retry
from agentbox.analyze import add_check_options, analysis_job, input_report, public_answer
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.eval.evidence import _check_retry_evidence

LOAD = "df = pd.read_csv('/workspace/data/data.csv')"
SCALE = "df['amount'] = df['amount'].astype('int64') // 10**9"
FIRST = LOAD + "\n" + SCALE + "\nraise ValueError('after write')"
REPEAT = SCALE + "\nprint('wrong units')"
FIX = LOAD + "\n" + SCALE + "\nprint('@total[9]')"
OK = {"status": "ok"}
BAD = {"status": "error", "error": {"ename": "ValueError", "evalue": "after write"}}
ANSWER = {"status": "ok", "stdout": "@total[9]"}
JOB = {"question": "sum", "files": ["data.csv"], "format": "@total[integer]"}


def proposals(mode, *replies):
    out = []
    for n, source in enumerate(replies, 1):
        if source.startswith("@"):
            out.append(source if mode == "tools" else "FINAL ANSWER: " + source)
        else:
            out.append(
                scripted_call(source, str(n)) if mode == "tools" else f"```python\n{source}\n```"
            )
    return out


@pytest.mark.parametrize("mode", ["tools", "codeblock"])
@pytest.mark.parametrize("strategy", ["structured", "full", "truncate"])
def test_prevented_cell_is_not_an_execution_or_replay_and_can_recover(mode, strategy):
    replies = proposals(mode, FIRST, REPEAT, FIX, "@total[9]")
    result, model, session, states, events = run(
        replies, [OK, BAD, ANSWER], payload=JOB, agent_mode=mode, context_strategy=strategy
    )
    assert result["status"] == "succeeded" and result["steps"] == 4
    assert result["execution_errors"] == 1 and result["retry_block_count"] == 1
    assert result["column_helper_ready"] and result["retry_guard"]
    assert result["verification"] == "execution_matched" and result["evidence_step"] == 3
    assert result["trace"][1]["status"] == "retry_blocked"
    assert not {"observation", "stdout_fields_sha256"} & result["trace"][1].keys()
    assert (events.count("code"), events.count("observation"), events.count("retry_blocked")) == (
        2,
        2,
        1,
    )
    assert session.codes[0] == preview_code(["data.csv"]) and definition() in session.codes[0]
    assert [s.strip() for s in session.codes[1:]] == [FIRST, FIX]
    assert all("column_keys" in c["messages"][0]["content"] for c in model.calls)
    repair = model.calls[2]["messages"][-1]
    assert "未执行" in repair["content"] and "原文件" in repair["content"]
    if mode == "tools":
        assert repair["role"] == "tool" and repair["tool_call_id"] == "2"
    else:
        assert repair["role"] == "user"
    blocked = states[2]
    assert blocked["retry_pending"] and len(blocked["codes"]) == 2
    assert (
        blocked["codes"] == states[1]["codes"]
        and blocked["retry_watch"] == states[1]["retry_watch"]
    )
    assert len(blocked["replay_digests"]) == 2 and len(blocked["code_statuses"]) == 2
    assert not states[-1]["retry_pending"] and not states[-1]["retry_watch"]
    for key in ("retry_guard", "column_helper_ready", "retry_block_count"):
        assert public_answer(result)[key] == result[key]


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_raw_duplicate_check_happens_before_pandas_renames_headers(
    tmp_path, suffix, monkeypatch, capsys
):
    import tempfile

    import pandas as pd

    from agentbox.agent.prompts import _agentbox_preview

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    frame = pd.DataFrame([[1, 2]], columns=["amount", "amount"])
    name = "same." + suffix
    if suffix == "xlsx":
        frame.to_excel(tmp_path / name, index=False, engine="openpyxl")
    else:
        frame.to_csv(tmp_path / name, index=False)
    with pytest.raises(ValueError, match="Duplicate raw column labels"):
        _agentbox_preview([name], str(tmp_path) + "/")
    _agentbox_preview([name], str(tmp_path) + "/", check_headers=False)
    assert "amount.1" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "again"),
    [
        ("df['amount '] *= 100", "df[column_keys(df, 'amount')] *= 100"),
        ("df[column_keys(df, ' amount')] *= 100", "df['amount '] *= 100"),
        ("by, key = column_keys(df, ['region','amount'])\ndf[key] *= 100", "df['amount '] *= 100"),
        ("df['amount '] *= 100", "by, key = column_keys(df, ('region','amount'))\ndf[key] *= 100"),
    ],
)
def test_mixed_column_references_cannot_repeat_a_failed_update_after_resume(change, again):
    first = LOAD + "\n" + change + "\nfail()"
    replies = proposals("codeblock", first, again, FIX, "@total[9]")
    result, _, session, states, _ = run(
        replies, [OK, BAD, ANSWER], payload=JOB, agent_mode="codeblock"
    )
    assert result["retry_block_count"] == 1 and len(session.codes) == 3
    checkpoint = State.model_validate_json(json.dumps(states[1])).model_dump(mode="json")
    recovered = SequenceSession(ANSWER)
    replay = asyncio.run(
        CodeAct(Settings(agent_mode="codeblock"), ScriptedLLM(replies[1:])).run(
            recovered, JOB, resume=checkpoint
        )
    )
    assert replay["retry_block_count"] == 1 and [s.strip() for s in recovered.codes] == [FIX]
    assert replay["trace"][1]["retry_flags"][0]["operation"] == "Mult"


def test_literal_columns_are_exact_and_alias_unpacking_is_conservative():
    change = "df['amount '] *= 100"
    watch = inspect_retry(change, 1, []).after_failure
    assert not inspect_retry("df['amount'] *= 100", 2, watch).flags
    assert inspect_retry("df['amount'] = source\n" + change, 2, watch).flags
    unpack = "[by, key] = column_keys(df, ['region','amount'])"
    aliases = inspect_retry(unpack, 2, watch).aliases
    assert aliases == {"by": ("df", "region"), "key": ("df", "amount")}
    assert inspect_retry("df[key] *= 100", 3, watch, aliases).flags
    assert not inspect_retry("df[by] *= 100", 3, watch, aliases).flags
    assert not inspect_retry("by,key = other()\ndf[key] *= 100", 3, watch, aliases).flags
    assert not inspect_retry("a,b=column_keys(df,['amount'])", 2, watch).aliases
    assert not inspect_retry("key, = column_keys(df, [dynamic])", 2, watch).aliases
    assert not inspect_retry("df[column_keys(df,'amount')] = original\n" + change, 3, watch).flags
    assert not inspect_retry("df['amount '] = original\ndf[key] *= 100", 3, watch, aliases).flags
    assert not inspect_retry("df['amount '] = original", 3, watch).after_success


def test_timeout_and_changed_literal_preserve_scalar_alias_and_watch_across_recovery():
    first = "key=column_keys(df,'timestamp')\ndf[key] //= 10**9\nfail()"
    retry = "df[key] //= 1_000_000_000\nprint('different cell')"
    replies = proposals("tools", first, retry, FIX, "@total[9]")
    data = [OK, {"status": "timeout"}, ANSWER]
    result, _, _, states, _ = run(replies, data, payload=JOB)
    assert result["timeouts"] == 1 and result["retry_block_count"] == 1
    assert states[1]["retry_aliases"] == {"key": ["df", "timestamp"]}
    session = SequenceSession(ANSWER)
    again = asyncio.run(
        CodeAct(Settings(), ScriptedLLM(replies[1:])).run(session, JOB, resume=states[1])
    )
    assert again["retry_block_count"] == 1 and session.codes == [FIX]
    assert not inspect_retry("df[key] //= 10**1000000", 2, []).flags


@pytest.mark.parametrize("mode", ["tools", "codeblock"])
@pytest.mark.parametrize("start", [1, 2])
def test_resume_before_and_after_refusal_remembers_maybe_mutated_columns(start, mode):
    replies = proposals(mode, FIRST, REPEAT, FIX, "@total[9]")
    _, _, _, states, _ = run(replies, [OK, BAD, ANSWER], payload=JOB, agent_mode=mode)
    checkpoint = State.model_validate_json(json.dumps(states[start])).model_dump(mode="json")
    session = SequenceSession(ANSWER)
    retry = ScriptedLLM(replies[start:])
    result = asyncio.run(
        CodeAct(Settings(agent_mode=mode), retry).run(session, JOB, resume=checkpoint)
    )
    assert len(session.codes) == 1 and session.codes[0].strip() == FIX
    assert result["retry_block_count"] == 1 and result["execution_errors"] == 1
    assert result["evidence_step"] == 3 and result["column_helper_ready"]
    for disabled in ["retry_guard", "column_matching"]:
        with pytest.raises(ValueError, match="during recovery"):
            asyncio.run(
                CodeAct(Settings(), ScriptedLLM([])).run(
                    SequenceSession(), {**JOB, disabled: False}, resume=checkpoint
                )
            )


@pytest.mark.parametrize("mode", ["tools", "codeblock"])
def test_cannot_submit_older_answer_after_guard_or_bypass_by_repetition(mode):
    early = proposals(mode, "print('@total[9]')", FIRST, REPEAT, "@total[9]")
    result, *_ = run(early, [OK, ANSWER, BAD], payload=JOB, agent_mode=mode)
    assert result["error"] == "unresolved_retry" and not result["answer"]
    again = proposals(mode, FIRST, REPEAT, "# alternate retry\n" + REPEAT)
    result, _, session, *_ = run(again, [OK, BAD], payload=JOB, agent_mode=mode)
    assert result["error"] == "retry_guard_limit" and result["retry_block_count"] == 2
    assert len(session.codes) == 2 and result["steps"] == 3
    result, *_ = run(
        proposals(mode, FIRST, REPEAT), [OK, BAD], payload=JOB, agent_mode=mode, max_steps=2
    )
    assert result["error"] == "retry_guard_limit"


def test_unknown_output_after_refusal_requires_fresh_evidence():
    actions = proposals("tools", FIRST, REPEAT, "print(123)", "@total[9]", "@total[9]")
    result, *_ = run(actions, [OK, BAD, {"status": "ok", "stdout": "123"}], payload=JOB)
    assert result["error"] == "evidence_missing" and not result["answer"]


def test_opt_out_disables_both_and_failure_does_not_install_helper():
    payload = {**JOB, "column_matching": False, "retry_guard": False}
    result, llm, session, *_ = run(
        proposals("tools", FIRST, REPEAT, "@total[9]"), [OK, BAD, ANSWER], payload=payload
    )
    assert len(session.codes) == 3 and "def column_keys" not in session.codes[0]
    assert not result["column_helper_ready"] and not result["retry_guard"]
    assert "column_keys" not in llm.calls[0]["messages"][0]["content"]
    failed, model, *_ = run([], [BAD], payload=JOB)
    assert (
        not model.calls
        and failed["error"] == "preview_failed"
        and not failed["column_helper_ready"]
    )
    plain, model, session, *_ = run(["no table"], [], payload={"question": "ok"})
    assert not session.codes and not plain["column_helper_ready"]
    assert "column_keys" not in model.calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("feedback", [False, True])
def test_helpers_only_describe_key_errors_if_feedback_is_enabled(feedback):
    bad = {"status": "error", "error": {"ename": "KeyError", "evalue": "'amount'"}}
    result, llm, *_ = run(
        proposals("tools", "df['amount']", FIX, "@total[9]"),
        [OK, bad, ANSWER],
        payload=JOB,
        error_feedback=feedback,
    )
    assert ("[Column helper]" in llm.calls[1]["messages"][-1]["content"]) is feedback
    assert result["status"] == "succeeded" and "column_hint_count" not in result


@pytest.mark.parametrize("name", ["column_matching", "retry_guard"])
def test_api_cli_and_raw_payload_are_strict(name):
    parser = argparse.ArgumentParser()
    parser.set_defaults(question="sum", files=["data.csv"], format=None)
    add_check_options(parser)
    assert getattr(analysis_job(parser.parse_args([])), name) is True
    assert (
        getattr(analysis_job(parser.parse_args(["--no-" + name.replace("_", "-")])), name) is False
    )
    with pytest.raises(ValidationError):
        Job(**JOB, **{name: "false"})
    with pytest.raises(ValueError, match="booleans"):
        run([], [], payload={**JOB, name: 1})


def test_independent_reference_and_cli_accept_only_unique_trimmed_headers():
    spec = GroupSumCheck(group_by="region", value="amount")
    data = b" region,amount \nEast,2\nWest,1\n"
    assert reference(spec, data).groups == 2
    job = Job(question="sum", files=["data.csv"], group_sum_check=spec)
    assert input_report(job, {"data.csv": data})["group_sum_check"]["groups"] == 2
    with pytest.raises(BoxError):
        reference(spec, data, column_matching=False)
    for ambiguous in [
        b"region,amount,amount \nA,1,1\nB,2,2\n",
        b"region,region ,amount\nA,A,1\nB,B,2\n",
    ]:
        with pytest.raises(BoxError):
            reference(spec, ambiguous)


def test_pending_retry_survives_inspection_and_self_copy_but_not_fresh_input():
    watch = inspect_retry(FIRST, 1, []).after_failure
    assert watch
    assert inspect_retry("df=df.copy()\n" + REPEAT, 2, watch).flags
    assert inspect_retry("print(df.shape)", 2, watch).after_success == watch
    assert inspect_retry("df['other']=0\n" + REPEAT, 2, watch).flags
    assert inspect_retry("df[column_keys(df,'amount ')] //= 10**9", 2, watch).flags
    assert inspect_retry("c=column_keys(df,'amount')\ndf[c] //= 10**9", 2, watch).flags
    assert not inspect_retry("df['amount'] //= 100", 2, watch).flags
    assert not inspect_retry(FIX, 3, watch).flags
    assert inspect_retry(FIX, 3, watch).after_failure
    assert not inspect_retry(FIX, 3, watch).after_success
    assert "amount" not in json.dumps(inspect_retry(REPEAT, 2, watch).flags)


def test_frozen_guard_audit_separates_blocked_predictions_and_actual_observations():
    events = []

    async def emit(kind, data):
        events.append({"type": kind, "data": data})

    replies = proposals("tools", FIRST, REPEAT, FIX, "@total[9]")
    result = asyncio.run(
        CodeAct(Settings(), ScriptedLLM(replies)).run(
            SequenceSession(OK, BAD, ANSWER), JOB, emit=emit
        )
    )
    trace = {"steps": result.pop("trace"), "events": events}
    assert result["prompt_version"] == PROMPT_VERSION
    _check_retry_evidence(result, trace)
    for patch in ({"evidence_step": 1}, {"retry_block_count": 0}, {"column_helper_ready": False}):
        with pytest.raises(ValueError):
            _check_retry_evidence({**result, **patch}, trace)
    modified = copy.deepcopy(trace)
    modified["steps"][1]["observation"] = "invented"
    with pytest.raises(ValueError):
        _check_retry_evidence(result, modified)


@pytest.mark.parametrize("mode", ["codeblock", "tools"])
def test_raw_group_task_requests_reload_without_leaking_reference_values(mode):
    job = Job(
        question="rank",
        files=["data.csv"],
        group_sum_check=GroupSumCheck(group_by="region", value="amount"),
    )
    original = b"region,amount \nPrivateX,87061\nPrivateY,5304\n"
    wrong = "@region[Other] @first[90] @second[5] @gap[85]"
    right = "@region[PrivateX] @first[87061] @second[5304] @gap[81757]"
    model = ScriptedLLM(
        proposals(mode, FIRST, REPEAT, "print(stale)", wrong, "print(fresh)", right)
    )
    session = SequenceSession(
        OK, BAD, {"status": "ok", "stdout": wrong}, {"status": "ok", "stdout": right}
    )
    result = asyncio.run(
        CodeAct(Settings(agent_mode=mode), model).run(
            session, job.model_dump(exclude_none=True), inputs={"data.csv": original}
        )
    )
    assert result["status"] == "succeeded" and result["retry_block_count"] == 1
    assert result["verification"] == "group_sum_matched" and result["evidence_corrections"] == 1
    assert result["evidence_step"] == 5
    assert "df.groupby(by)[value]" in model.calls[0]["messages"][0]["content"]
    assert "df.groupby(by)[value]" in model.calls[4]["messages"][-1]["content"]
    assert "df.groupby(by)[value]" in model.calls[2]["messages"][0]["content"]
    for prompt in (
        model.calls[2]["messages"][0],
        model.calls[2]["messages"][-1],
        model.calls[4]["messages"][-1],
    ):
        text = prompt["content"]
        assert "重新读取" in text and "原始单位" in text
        assert not any(key in text for key in ("PrivateX", "PrivateY", "87061", "5304", "81757"))
    assert "不做单位换算" not in model.calls[-1]["messages"][0]["content"]
