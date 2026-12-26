"""Explain a saved sales diagnostic offline. Does not execute recorded code or contact services."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "normal": ("正常提问", None),
    "copy_error": ("把正确的差额抄错", "evidence_mismatch"),
    "calculation_error": ("代码和回答一起算错", "group_sum_mismatch"),
}
LABELS = {
    "injected": "故障脚本",
    "local_qwen": "本机 Qwen",
    "ok": "执行成功",
    "final": "提交答案",
    "evidence_missing": "缺少依据",
    "evidence_mismatch": "回答和输出不一致",
    "group_sum_mismatch": "原表复算不一致",
    "invalid_action": "动作解析失败",
    "invalid_format": "格式有误",
    "error": "执行报错",
}


def expected(fixture: bytes) -> dict[str, str]:
    """Check the public example by reading it without the agent, pandas or Docker."""
    totals: Counter[str] = Counter()
    for row in csv.DictReader(io.StringIO(fixture.decode("utf-8-sig"), newline="")):
        totals[row["region"]] += int(row["amount"])
    (name, top), (_, second) = totals.most_common(2)
    return {"region": name, "first": str(top), "second": str(second), "gap": str(top - second)}


def verify(case: dict, fields: dict[str, str]) -> None:
    """Reject conflated scripted/model actions and inconsistent terminal claims."""
    _, fault = CASES[case["scenario"]]
    steps = case["steps"]
    fixed = 2 if fault else 0
    if case["injected"] != fixed or case["model_calls"] != len(steps) - fixed:
        raise ValueError("Incorrect call counts")
    if fault and (len(steps) < 2 or steps[1]["status"] != fault):
        raise ValueError("Injected fault missing")
    points = case["checkpoints"]
    if not points or points[0]["step"] != 0 or not points[-1]["finished"]:
        raise ValueError("Missing preview or terminal checkpoint")
    before = points[0]
    if before["codes"] != 1 or before["messages"] != 2 or before["statuses"] != ["ok"]:
        raise ValueError("Invalid preview checkpoint")
    for i, step in enumerate(steps):
        scripted = i < fixed
        if step["source"] != ("injected" if scripted else "local_qwen") or (
            scripted != (step["provider_usage"] is None)
        ):
            raise ValueError("Invalid action source")
        if before["step"] != i or before["messages"] != step["messages_before"]:
            raise ValueError("Mismatched pre-call state")
        if i + 1 >= len(points):
            raise ValueError("Missing checkpoint")
        after = points[i + 1]
        if (
            after["step"] != i + 1
            or after["codes"] - before["codes"] not in (0, 1)
            or after["codes"] != after["digests"]
            or after["codes"] != len(after["statuses"])
            or (before["evidence_retry"] and not after["evidence_retry"])
        ):
            raise ValueError("Mismatched post-call state")
        before = after
    if (
        points[-1]["step"] != len(steps)
        or len(points) not in (len(steps) + 1, len(steps) + 2)
        or int(points[-1]["evidence_retry"]) != case["corrections"]
    ):
        raise ValueError("Inconsistent state history")
    if case["passed"]:
        number = case["evidence_step"]
        if (
            case["verification"] != "group_sum_matched"
            or case["error"] is not None
            or case["fields"] != fields
            or not steps
            or steps[-1]["status"] != "final"
            or type(number) is not int
            or not 1 <= number < len(steps)
            or not steps[number - 1]["has_output_fields"]
            or steps[number - 1]["status"] != "ok"
            or any(s["has_output_fields"] for s in steps[number:])
        ):
            raise ValueError("Invalid answer or evidence step")
    elif case["fields"] or not case["error"] or case["verification"] != "unverified":
        raise ValueError("Invalid failure")


def render(report: dict, fixture: bytes) -> str:
    fingerprint = hashlib.sha256(fixture.replace(b"\r\n", b"\n")).hexdigest()
    if report["complete"] is not True or report["fixture_sha256"] != fingerprint:
        raise ValueError("Missing completion or mismatched sales.csv")
    if [c["scenario"] for c in report["cases"]] != list(CASES):
        raise ValueError("Expected all three scenarios")
    fields = expected(fixture)
    retest = report["prompt_version"] == "agentbox-codeact-v1.3.1"
    source = "sales-diagnostics-v131.json" if retest else "sales-diagnostics.json"
    command = "python examples/replay_sales.py" + (" --retest" if retest else "")
    lines = [
        "# 销售表逐轮回放",
        "",
        f"模型 `{report['model']['model']}`，提示版本 `{report['prompt_version']}`。"
        f"独立读取[销售表](../examples/sales.csv)得到 {fields['region']} 第一，"
        f"两组总额为 {fields['first']} 和 {fields['second']}，差额 {fields['gap']}。",
        "",
        "每个场景从一个新的 IPython 会话开始。预览已经执行 1 段代码，模型调用次数仍为 0。"
        "表格中的轮次包含脚本动作，消息数按每次调用前与保存检查点后统计。"
        "变量数只统计 Agent 最近一次查看到的变量摘要，不能代表内核的全部对象。",
    ]
    for case in report["cases"]:
        verify(case, fields)
        label, _ = CASES[case["scenario"]]
        lines += [
            "",
            f"## {label}",
            "",
            f"脚本提供 {case['injected']} 次动作，模型实际调用 {case['model_calls']} 次。"
            f"触发依据纠正 {case['corrections']} 次。",
            "",
            "|轮次|回复来源|动作结果|消息数|累计执行段数|变量摘要数|已用纠正机会|",
            "|---:|---|---|---:|---:|---:|---|",
        ]
        for i, step in enumerate(case["steps"], 1):
            after = case["checkpoints"][i]
            status = LABELS.get(step["status"], step["status"])
            changed = f"{step['messages_before']} → {after['messages']}"
            used = "是" if after["evidence_retry"] else "否"
            lines.append(
                f"|{i}|{LABELS[step['source']]}|{status}|{changed}|{after['codes']}|"
                f"{after['variables']}|{used}|"
            )
        lines += ["", f"终态为 `{case['verification']}`。"]
        if case["passed"]:
            lines[-1] += f"字段依据来自第 {case['evidence_step']} 轮。"
        else:
            lines[-1] += f"失败原因是 `{case['error']}`，未交付答案。"
    lines += [
        "",
        "故障场景的前两个动作是脚本指定的，后续回复来自本机模型。"
        "这三个案例用来理解控制流程，不能据此估计整体纠错率。",
        "",
        f"运行 `{command}` 可读取[保存的状态]({source})，"
        "核对输入、调用次数、状态变化及最终字段并重新生成本页。回放不执行历史代码。"
        "详见[代码定位与核对边界](answer-checks.md)。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retest", action="store_true", help="Show v1.3.1 after field-level hints")
    args = parser.parse_args()
    name = "sales-diagnostics-v131.json" if args.retest else "sales-diagnostics.json"
    report = json.loads((ROOT / "docs" / name).read_text("utf8"))
    version = "agentbox-codeact-v1.3.1" if args.retest else "agentbox-codeact-v1.3"
    if report["prompt_version"] != version:
        raise ValueError("Incorrect version for this replay")
    print(render(report, (ROOT / "examples/sales.csv").read_bytes()), end="")


if __name__ == "__main__":
    main()
