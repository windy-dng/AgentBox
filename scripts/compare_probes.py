"""Rebuild both first-action requests, then reparse captured outputs without execution."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

from local_model import ROOT

from agentbox.agent.codeact import parse_action
from agentbox.agent.context import ContextStrategy, observation
from agentbox.agent.llm_client import LLMResponse
from agentbox.agent.prompts import _agentbox_preview, system_prompt, user_message
from agentbox.eval.dabench import load
from agentbox.eval.splits import freeze


def read_probe(path: Path, legacy: bool) -> dict:
    raw = path.read_bytes()
    probe = json.loads(raw)
    data = ROOT / "data/dabench"
    questions, _, audit = load(data)
    ids = freeze(data, list(questions), audit["manifest_sha256"])["tune"][: len(probe["ids"])]
    if not (
        0 < len(ids) <= 5
        and probe["complete"] is True
        and probe["generated_cells_executed"] == 0
        and probe["model_calls"] == len(ids)
        and probe["ids"] == ids == [r["id"] for r in probe["rows"]]
        and probe["split"] == "tune"
        and probe["kind"] == "first_action_only_no_execution"
        and probe["manifest"] == audit["manifest_sha256"]
        and probe["prompt_version"]
        == ("agentbox-codeact-v1.0" if legacy else "agentbox-codeact-v1.1")
    ):
        raise ValueError("Incomplete or mismatched probe")
    outcomes = []
    for row in probe["rows"]:
        q = questions[row["id"]]
        with redirect_stdout(io.StringIO()) as buf:
            _agentbox_preview([q["file_name"]], str(data / "da-dev-tables") + "/")
        preview = observation(
            dict(status="ok", stdout=buf.getvalue()),
            ContextStrategy.STRUCTURED,
            feedback=True,
            head=2000,
            tail=1000,
        )
        payload = {k: q[k] for k in ("question", "format", "constraints")}
        msgs = [
            dict(
                role="system",
                content=system_prompt(
                    "codeblock", True, first_cell=not legacy, version=probe["prompt_version"]
                ),
            ),
            dict(role="user", content=user_message(payload, preview)),
        ]
        if (
            hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
            != row["request_sha256"]
        ):
            raise ValueError("Input or prompt mismatch")
        response = LLMResponse.model_validate(row["response"])
        try:
            cell, _ = parse_action(response, "codeblock")
            if cell:
                ast.parse(cell)
                result = "python_syntax_ok"
            else:
                result = "direct_answer"
        except (SyntaxError, ValueError, RecursionError):
            result = "invalid"
        if result != row["action"]:
            raise ValueError("First action differs from evidence")
        if (
            result == "invalid"
            and "FINAL ANSWER:" in response.content
            and "\x60\x60\x60" in response.content
        ):
            outcomes.append("代码混有答案")
        else:
            outcomes.append(
                {
                    "invalid": "不合法",
                    "direct_answer": "直接作答",
                    "python_syntax_ok": "单段代码通过语法检查",
                }[result]
            )
    probe.update(outcomes=outcomes, sha=hashlib.sha256(raw).hexdigest())
    return probe


def compare(old: str, new: str) -> str:
    folder = ROOT / "results/eval-probes"
    if not all(re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z", i) for i in [old, new]):
        raise ValueError("Expected local probe IDs")
    a = read_probe(folder / old / "probe.json", True)
    b = read_probe(folder / new / "probe.json", False)
    if a["model"] != b["model"] or a["ids"] != b["ids"]:
        raise ValueError("Mismatched models or questions")
    n = len(a["ids"])
    meta = a["model"]
    out = [
        "# 本地 Qwen 首轮提示消融",
        "",
        f"同一批 {n} 道 DABench 调试题，每组每题请求一次。仅改变首轮系统提示。模型为 {meta['model']}，量化为 {meta['quantization']}，Ollama 版本为 {meta['version']}。两组共 {2 * n} 次真实请求。",
        "",
        "旧版同时说明执行和最终作答格式。新版首轮只要求生成一段代码，后续再给出作答协议。两组都以固定的只读程序预览数据。程序仅解析模型回复并检查 Python 语法，未运行模型生成的代码。",
        "",
        "|题号|原提示|首轮只写代码|",
        "|---|---|---|",
    ]
    for i, left, right in zip(a["ids"], a["outcomes"], b["outcomes"], strict=True):
        out.append(f"|{i}|{left}|{right}|")
    out += ["", "|组别与证据|首轮通过|输入 token 合计|输出 token 合计|", "|---|---:|---:|---:|"]
    for name, group in [(old, a), (new, b)]:
        totals = []
        for key in ["prompt_tokens", "completion_tokens"]:
            counts = [r["response"]["usage"].get(key) for r in group["rows"]]
            totals.append(str(sum(counts)) if None not in counts else "TBD")
        ok = group["outcomes"].count("单段代码通过语法检查")
        out.append(f"|[{group['prompt_version']}]({name}/probe.json)|{ok}/{n}|{'|'.join(totals)}|")
    out += [
        "",
        "这是根据同一调试样本修改提示后的复测，只评价单段代码协议和语法。无法据此推算执行成功率、答案准确率、修复率或留出集收益。两次均含本机冷启动，不比较延迟。",
        "",
        f"原始文件 SHA-256 分别为 \x60{a['sha']}\x60 和 \x60{b['sha']}\x60。",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args()
    body = compare(args.old, args.new)
    (ROOT / "results/eval-probes/comparison.md").write_text(body, encoding="utf8")
    print(body)
