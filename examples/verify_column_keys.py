"""Exercise column lookup on a prior failure and a separate, fresh model turn sequence."""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/evidence"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]
from examples import column_keys as helper  # noqa: E402
from examples import recheck_columns as base  # noqa: E402
from examples.retry_audit import repeated_updates  # noqa: E402


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_trace(folder: Path, name: str) -> bytes:
    path = folder / name
    if (
        path.resolve().parent != folder.resolve()
        or path.is_symlink()
        or path.stat().st_size > 8_388_608
    ):
        raise ValueError("Unexpected trial file")
    return path.read_bytes()


def inputs(batch: str) -> tuple[dict, bytes, tuple[str, ...], dict, dict, dict]:
    from run_dabench import plan

    previous = base.audit(batch)
    if not previous["same_literal_keys"]:
        raise ValueError("Expected the same literal requests in the two source trials")
    raw = read_trace(EVIDENCE / batch, "on.json")
    if digest(raw) != previous["cases"][1]["trace_sha256"]:
        raise ValueError("Source trace changed")
    keys = base.literal_columns(json.loads(raw)["result"]["trace"][0]["code"])
    if not keys or len(keys) > 50 or any(len(key) > 128 for key in keys):
        raise ValueError("Expected bounded literal keys")
    _, (_, questions, labels, data) = plan("evidence")
    task = questions[base.QUESTION]
    table = (data / "da-dev-tables" / task["file_name"]).read_bytes()
    if digest(table) != base.TABLE:
        raise ValueError("Input CSV changed")
    reader = csv.reader(io.StringIO(table.decode("utf-8-sig"), newline=""))
    names = next(reader)
    rows = sum(1 for row in reader if row)
    # Derive an independent positional reference. Never send it to the model session.
    positions = []
    for key in keys:
        matches = [i for i, name in enumerate(names) if name.strip() == key.strip()]
        if not key.strip() or len(matches) != 1 or matches[0] in positions:
            raise ValueError("Requests must resolve to distinct, unique columns")
        positions.append(matches[0])
    expected = {
        "source_batch": batch,
        "source_traces": [case["trace_sha256"] for case in previous["cases"]],
        "question_id": base.QUESTION,
        "selected_after_failure": True,
        "table_sha256": base.TABLE,
        "model": previous["model"],
        "image": previous["image"],
        "source": previous["source"],
        "configuration": previous["configuration"],
        "helper_sha256": digest(helper.definition().encode()),
        "instruction_sha256": digest(helper.USAGE.encode()),
    }
    reference = {"positions": positions, "total": len(names), "rows": rows}
    return expected, table, keys, reference, task, labels[base.QUESTION]


def lookup_cell(name: str, keys: tuple[str, ...], positions: list[int]) -> str:
    # Only repr of validated, built-in literal values crosses the boundary, never old code.
    return f"""import pandas as pd, json
frame = pd.read_csv({("/workspace/data/" + name)!r})
before = frame.copy(deep=True)
keys = {keys!r}
picked = frame[column_keys(frame, keys)]
pd.testing.assert_frame_equal(picked, before.iloc[:, {positions!r}])
pd.testing.assert_series_equal(frame[column_keys(frame, keys[-1])], before.iloc[:, {positions[-1]}])
pd.testing.assert_frame_equal(frame, before)
print(json.dumps(dict(rows=len(frame), columns=len(frame.columns), selected=len(picked.columns),
                      matched=True, unchanged=True)))"""


def check_lookup(record: dict, count: int, total: int, rows: int) -> None:
    if (
        set(record) != {"rows", "columns", "selected", "matched", "unchanged"}
        or any(type(record[k]) is not int for k in ("columns", "selected", "rows"))
        or not 0 < count <= total
        or rows < 1
        or record["rows"] != rows
        or record.get("columns") != total
        or record.get("selected") != count
        or record.get("matched") is not True
        or record.get("unchanged") is not True
    ):
        raise ValueError("Incomplete table selection check")


def mentions(result: dict) -> list[int]:
    """This is a syntactic observation, not a guarantee that the call ran."""
    steps = []
    for item in result["trace"]:
        if "observation" not in item or not item.get("code"):
            continue
        try:
            tree = ast.parse(item["code"])
        except (SyntaxError, ValueError, RecursionError):
            continue
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "column_keys"
            for node in ast.walk(tree)
        ):
            steps.append(item["step"])
    return steps


def summarize(raw: bytes, labels: dict) -> dict:
    from agentbox.eval.scorer import score

    data = json.loads(raw)
    result = data["result"]
    answer = result["answer"] if result["status"] == "succeeded" else ""
    hit = score(answer, labels)["correct"]
    report = base.summarize(True, result, data["exceptions"], hit)
    report["trace_sha256"] = digest(raw)
    report["call_syntax_steps"] = mentions(result)
    return report


def audit(batch: str) -> dict:
    if not re.fullmatch(r"keys-[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", batch):
        raise ValueError("Expected a keys trial directory name")
    folder = EVIDENCE / batch
    if folder.resolve().parent != EVIDENCE.resolve() or folder.is_symlink():
        raise ValueError("Unexpected trial directory")
    report = json.loads(read_trace(folder, "summary.json"))
    header, table, keys, ref, _, labels = inputs(report["source_batch"])
    lookup_raw = read_trace(folder, "lookup.json")
    probe = json.loads(lookup_raw)
    check_lookup(probe, len(keys), ref["total"], ref["rows"])
    raw = read_trace(folder, "model.json")
    expected = dict(
        header,
        batch=batch,
        complete=True,
        lookup_sha256=digest(lookup_raw),
        lookup=probe,
        model_trial=summarize(raw, labels),
    )
    if report != expected:
        raise ValueError("Trial does not match the saved outputs or original inputs")
    # A separate read-only review. Never mutate the measured record or its score.
    trace = json.loads(raw)["result"]["trace"]
    return {**report, "retry_flags": repeated_updates(trace), "time_check": time_check(table)}


def time_check(table: bytes) -> dict:
    """Counterfactual on the pinned table. No execution of historical cells or refitting."""
    if digest(table) != base.TABLE:
        raise ValueError("Unexpected source for time check")
    rows = csv.reader(io.StringIO(table.decode("utf-8-sig"), newline=""))
    index = next(rows).index("timestamp")
    seconds = {
        int(
            datetime.strptime(row[index], "%b %d %Y %I:%M:%S %p")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        for row in rows
        if row
    }
    twice = {value // 10**9 for value in seconds}
    return {"distinct_seconds": len(seconds), "distinct_after_repeat": len(twice)}


def render(report: dict) -> str:
    """The narrative is specific to this reviewed trace. New trials require a new review."""
    record = report["model_trial"]
    original = json.loads((ROOT / "docs/column-case.json").read_text("utf8"))
    select = report["lookup"]
    check_lookup(select, 9, 10, 96)
    if (
        report["complete"] is not True
        or report["selected_after_failure"] is not True
        or report["question_id"] != base.QUESTION
        or report["source_traces"] != [c["trace_sha256"] for c in original["cases"]]
        or report["source_batch"] != original["batch"]
        or any(
            report[k] != original[k]
            for k in ("table_sha256", "configuration", "source", "model", "image")
        )
        or report["helper_sha256"] != digest(helper.definition().encode())
        or report["instruction_sha256"] != digest(helper.USAGE.encode())
        or record["trace_sha256"]
        != "e46f4d642c9b6f82e5541f726d3e355785f3ccfbf9261fc5bfd31197f51f43ee"
        or record["status"] != "succeeded"
        or record["matched"] is not True
        or record["verification"] != "execution_matched"
        or record["turns"] != 4
        or record["action_status"] != ["error", "error", "ok", "final"]
        or record["analysis_exceptions"] != ["DTypePromotionError", "AttributeError", None]
        or record["call_syntax_steps"] != [1, 2, 3]
        or record["hint_steps"]
        or record["column_hints"] is not True
        or report["retry_flags"]
        != [dict(failed_step=2, retry_step=3, failed_line=2, retry_line=2, operation="FloorDiv")]
        or report["time_check"] != {"distinct_seconds": 96, "distinct_after_repeat": 1}
    ):
        raise ValueError("Expected the reviewed model trace and matching helper")
    stats = report["time_check"]
    return f"""# 为什么匹配了标签还要复核

第 590 号题在[原先两次复测](column-case.md)中都因重复动作停止。这里用两个全新的会话，先单独验证取列，再让模型从原题开始作答。样本是事后选择的失败题，历史分数保持不变。

**会话一验证取列。** 在 {select["rows"]} 行、{select["columns"]} 列的原始表中，使用原先两次失败时共同请求的 {select["selected"]} 个列名。函数同时去掉查询键和表头两端的空白来定位，返回原始列名。与按位置独立提取的结果逐行对比，值、类型和顺序均一致，原表未改变。

**会话二验证模型作答。** 只预装通用函数，在任务约束中加上使用说明，保留列名提示和强制核对。没有注入动作，也没有提供上个会话选出的列、答案或代码。Qwen 自己选择了六个特征和一个目标列，与会话一的九列清单不同。共 {record["turns"]} 轮，消耗 {record["tokens"]:,} token。

|轮次|实际动作|结果|
|---|---|---|
|1|调用取列函数，尝试拟合|日期时间与整数类型不兼容|
|2|把整列时间转为秒，再处理单个时间点|单个时间点没有 astype 方法，前面的赋值已经生效|
|3|再次换算整列时间，改用单个时间点的 value 属性|执行成功，输出字段|
|4|提交最终答案|与第 3 轮输出一致，且匹配公开标签|

**仍需复核。** 相邻两轮的第 2 行对同一列做了同一次整除。按原表时间独立复算，转成秒后有 {stats["distinct_seconds"]} 个不同值，再除一次十亿就只剩 {stats["distinct_after_repeat"]} 个。预测输入仍为秒，其他输入被模型设为零。这是特征处理问题，执行一致和标签匹配都不足以确认预测过程可靠。[固定其他条件的复算](column-keys-guide.md)解释了为什么错误没有影响这道题的得分。

重试时应从未修改过的源列生成新特征，或从原文件重建工作表。拟合前检查时间单位和不同值数量，预测输入使用同一转换方法。运行异常不会自动回滚 IPython 中已经发生的赋值。

[可选工具与使用限制](column-keys-guide.md) · [匿名计数](column-keys.json) · [重复换算检查](../examples/retry_audit.py)
"""


async def run(batch: str) -> None:
    from local_model import local_model
    from run_dabench import SANDBOX, configuration

    from agentbox.agent.codeact import CodeAct
    from agentbox.eval.embedded import LocalSession
    from agentbox.eval.runner import source_identity, stamp, write
    from agentbox.runtime.session_manager import SessionManager

    header, table, keys, ref, task, labels = inputs(batch)
    if header["source"] != source_identity():
        raise ValueError(
            "This historical trial requires v1.3.1 (bd2f946). Use current CodeAct directly for new runs."
        )
    cfg = configuration(SANDBOX, "key_probe_" + uuid4().hex, header["configuration"])
    if cfg.scripted or not header["configuration"]["require_evidence"]:
        raise ValueError("This trial requires real inference with strict evidence")
    name = task["file_name"]
    folder = EVIDENCE / ("keys-" + stamp())
    folder.mkdir(parents=True)
    print("Local evidence", folder.name, flush=True)
    report = dict(header, batch=folder.name, complete=False)
    write(folder / "summary.json", report)
    errors: list[str | None] = []

    class Observed(LocalSession):
        async def execute(self, code: str, timeout_s: float | None = None) -> dict:
            result = await super().execute(code, timeout_s)
            ename = (result.get("error") or {}).get("ename")
            known = {
                "KeyError",
                "ValueError",
                "TypeError",
                "NameError",
                "AttributeError",
                "SyntaxError",
                "IndexError",
                "DTypePromotionError",
                None,
            }
            errors.append(ename if ename in known else "other")
            return result

    async def progress(kind: str, event: dict) -> None:
        if kind == "observation":
            print("step", event["step"], event["status"], errors[-1], flush=True)

    manager = SessionManager(cfg)
    try:
        await manager.start()
        if manager.docker.image != header["image"]:
            raise ValueError("Sandbox image changed")
        async with LocalSession(manager) as probe:
            await probe.create_session()
            await probe.upload("data/" + name, table)
            await helper.prepare(probe, {})
            out = await probe.execute(lookup_cell(name, keys, ref["positions"]))
            if out["status"] != "ok" or out.get("truncated"):
                raise RuntimeError("Positional reference check did not complete")
            lookup = json.loads(out["stdout"])
            check_lookup(lookup, len(keys), ref["total"], ref["rows"])
            write(folder / "lookup.json", lookup)
            report.update(lookup=lookup, lookup_sha256=digest(read_trace(folder, "lookup.json")))
            write(folder / "summary.json", report)
            print("Selection checked", lookup, flush=True)
        async with local_model() as (model, identity), Observed(manager) as box:
            if identity != header["model"]:
                raise ValueError("Model identity or sampling options changed")
            await box.create_session()
            await box.upload("data/" + name, table)
            original = {k: task[k] for k in ("question", "format", "constraints")}
            original.update(files=[name], require_evidence=True, column_hints=True)
            job = await helper.prepare(box, original)
            result = await CodeAct(cfg, model).run(box, job, emit=progress)
            if errors[:2] != [None, None] or result["steps"] != model.completed:
                raise ValueError("Unexpected helper, preview or model call count")
            write(folder / "model.json", {"result": result, "exceptions": errors[2:]})
            report["model_trial"] = summarize(read_trace(folder, "model.json"), labels)
        if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
            raise RuntimeError("Residual experiment sessions")
    finally:
        await manager.shutdown()
    report["complete"] = True
    write(folder / "summary.json", report)
    print(json.dumps(audit(folder.name)["model_trial"], ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-local", metavar="SOURCE_CASE")
    mode.add_argument("--audit-local", metavar="KEYS_BATCH")
    mode.add_argument("--show", action="store_true", help="Read the reviewed counts offline")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.run_local:
        asyncio.run(run(args.run_local))
    elif args.audit_local:
        print(json.dumps(audit(args.audit_local), ensure_ascii=False, indent=2))
    elif args.show:
        print(render(json.loads((ROOT / "docs/column-keys.json").read_text("utf8"))), end="")
    else:
        print("Plan only. Two independent sessions, positional check then model trial. No calls.")


if __name__ == "__main__":
    main()
