"""Analyze the actual intersection of errored executions in two finished groups."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from run_dabench import BATCH, ID, OUT, ROOT, plan

from agentbox.eval.evidence import digest, verify_run
from agentbox.eval.runner import publish


def compare(path: Path, alt: Path, ids: list[int]) -> tuple[list[dict], int, list[int]]:
    matched = []
    same_initial = 0
    different = []
    for i in ids:
        pair = [json.loads((folder / f"trace_{i}.json").read_bytes()) for folder in (path, alt)]
        a, b = [t["steps"] for t in pair]
        if a and b and a[0].get("code") and a[0]["code"] == b[0].get("code"):
            same_initial += 1
        else:
            different.append(i)
        if not a or not b or a[0].get("status") != "error" or b[0].get("status") != "error":
            continue
        if not a[0].get("code") or a[0]["code"] != b[0].get("code"):
            continue
        if b[0]["observation"] != "执行失败" or a[0]["observation"] == "执行失败":
            raise ValueError("Unexpected first-error feedback")

        def turn(t: dict) -> str:
            result = t["question_result"]
            if result["correct"]:
                return "答对"
            return result["error"] or "返回值不符"

        error_type = re.search(r'"ename": "([A-Za-z0-9_]+)"', a[0]["observation"])
        matched.append(
            dict(
                id=i,
                reason=error_type[1] if error_type else "执行报错",
                base=turn(pair[0]),
                other=turn(pair[1]),
                steps=(len(a), len(b)),
            )
        )
    return matched, same_initial, different


def report(batch_id: str) -> str:
    if not re.fullmatch(ID, batch_id) or (BATCH / batch_id).is_symlink():
        raise ValueError("Invalid batch")
    info = json.loads((BATCH / batch_id / "batch.json").read_bytes())
    spec, inputs = plan(info["plan"]["stage"])
    runs = info["runs"]
    if (
        info["plan"] != spec
        or info["id"] != batch_id
        or info["binding"] != digest(dict(plan=spec, runs=runs))
    ):
        raise ValueError("Batch changed")
    indices = (0, 2)
    paths = []
    for n in indices:
        if not re.fullmatch(ID, runs[n]) or (OUT / runs[n] / ".running").exists():
            raise ValueError("Both groups must be finished")
        paths.append(OUT / runs[n])
    base, alt = [verify_run(p, *inputs) for p in paths]
    cfg = base["config"]
    if (
        cfg.get("error_feedback") is not True
        or {**cfg, "error_feedback": False} != alt["config"]
        or cfg["ids"] != spec["ids"]
        or cfg["split"] != spec["split"]
        or cfg["protocol"] != "codeact"
    ):
        raise ValueError("Expected only error_feedback to differ")
    pairs, identical, different = compare(*paths, spec["ids"])
    n = len(pairs)
    won = sum(t["base"] == "答对" for t in pairs)
    other = sum(t["other"] == "答对" for t in pairs)
    detail = [
        "# 错误反馈对照复核",
        "",
        f"使用 {cfg['split']} 的同一批 {len(spec['ids'])} 题。两组的冻结实验配置只有 error_feedback 不同。公开标签整题正确率分别为 {base['abq']:.1%} 和 {alt['abq']:.1%}。按各自的运行结果，出现执行错误的题数分别为 {base['error_cases']} 和 {alt['error_cases']}。",
        "",
        f"首轮有 {identical} 道题的非空代码逐字相同。另有 {len(different)} 道首轮代码不相同或缺失，题号为 {different}。固定种子并未保证每道题生成相同的代码。",
        "",
        f"下面只比较首轮非空代码逐字一致、两边都返回 error 的 {n} 道题。详细反馈组答对 {won} 道，隐藏详情组答对 {other} 道。这是按实际执行轨迹追加的描述性分析，未改变全组评分。",
        "",
        "|题号|详细组首个异常|详细组结果|隐藏组结果|两组模型回合|",
        "|---|---|---|---|---|",
    ]
    for p in pairs:
        i = p["id"]
        urls = [f"../../eval/{d.name}/trace_{i}.json" for d in paths]
        detail.append(
            f"|{i}|{p['reason']}|[{p['base']}]({urls[0]})|[{p['other']}]({urls[1]})|{p['steps'][0]} / {p['steps'][1]}|"
        )
    detail += [
        "",
        "每一道题各算一次，不按重试次数加权。答对指全部公开标签匹配。详细组看到异常类型、原因、截取的调用栈及可用的变量变化。隐藏组的失败观察只写“执行失败”，未保留具体异常，故无法确认两边的异常细节完全一致。该差异反映整套反馈策略的效果，无法单独归因于某一条错误信息。",
        "",
        "样本来自公开开发集，每个配置只运行一次。样本量和生成波动会影响结论。",
        "",
    ]
    return "\n".join(detail)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_id")
    args = parser.parse_args()
    body = report(args.batch_id)
    publish(BATCH / args.batch_id / "feedback.md", body)
    print(body)
