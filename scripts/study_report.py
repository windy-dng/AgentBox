"""Read-only evidence checks during a run; write only derivative reports when selected."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from check_batch import audit_batch
from run_dabench import BATCH, DATA, ID, OUT, ROOT, plan

from agentbox.eval.dabench import load
from agentbox.eval.evidence import digest, read_metadata, verified_rows, verify_run
from agentbox.eval.runner import publish
from agentbox.eval.scorer import score

NAMES = [
    "结构化 CodeAct",
    "单次生成",
    "隐藏错误详情",
    "完整观察",
    "截取首尾",
    "最多 5 步",
    "放宽重复限制",
]


def recovery(rows: list[dict]) -> tuple[list[int], list[int]]:
    triggered = [r["id"] for r in rows if r["execution_errors"] > 0]
    recovered = [r["id"] for r in rows if r["execution_errors"] > 0 and r["correct"]]
    return triggered, recovered


def ratio(num: int, denom: int) -> str:
    return f"{num}/{denom}" if denom else "无样本"


def reference() -> dict:
    ref = json.loads(Path("results/eval-probes/pilot-reference.json").read_bytes())
    if (
        ref["kind"] != "independent_reference_only"
        or ref["script_sha256"]
        != hashlib.sha256(Path("scripts/audit_pilot.py").read_bytes()).hexdigest()
    ):
        raise ValueError("Reference program changed")
    return ref


def prefix(batch_id: str) -> tuple[dict, list[tuple[Path, list[dict]]]]:
    if not re.fullmatch(ID, batch_id) or (BATCH / batch_id).is_symlink():
        raise ValueError("Bad experiment directory")
    info = json.loads((BATCH / batch_id / "batch.json").read_bytes())
    spec, inputs = plan(info["plan"]["stage"])
    split, questions, labels, data = inputs
    runs = info["runs"]
    if (
        batch_id != info["id"]
        or info["plan"] != spec
        or len(set(runs)) != len(spec["groups"])
        or len(runs) != len(spec["groups"])
        or info["binding"] != digest(dict(plan=spec, runs=runs))
    ):
        raise ValueError("Batch manifest mismatch")
    observed = []
    for rid, variant in zip(runs, spec["groups"], strict=True):
        if not re.fullmatch(ID, rid):
            raise ValueError("Incorrect run id")
        folder = OUT / rid
        if not (folder / "frozen.json").exists():
            break
        meta = read_metadata(folder, split)
        cfg = meta["config"]
        if (
            cfg["ids"] != spec["ids"]
            or cfg["split"] != spec["split"]
            or cfg["llm_model"] != spec["model"]
            or cfg["serving"] != info["environment"]["serving"]
            or cfg["sandbox_image"] != info["environment"]["image"]
            or any(cfg.get(k) != v for k, v in {**variant, **info.get("source", {})}.items())
        ):
            raise ValueError("Mismatched configuration")
        complete = (folder / "summary.json").is_file()
        rows = verified_rows(folder, meta, questions, labels, data, partial=not complete)
        if complete:
            verify_run(folder, *inputs)
        observed.append((folder, rows))
    return info, observed


def describe(info: dict, observed: list[tuple[Path, list[dict]]]) -> str:
    spec = info["plan"]
    total = len(spec["ids"]) * len(spec["groups"])
    all_rows = [r for _, rows in observed for r in rows]
    stage = {"pilot": "五题调试", "tune": "完整调试集", "holdout": "开发集内留出"}[spec["stage"]]
    status = {
        "completed": "已完成",
        "running": "进行中",
        "incomplete": "中断",
        "blocked": "未能启动",
    }[info["status"]]
    completed = info["status"] == "completed"
    if completed and (info["cleanup"] != "completed" or len(all_rows) != total):
        raise ValueError("Missing evidence or cleanup")
    report = [
        f"# AgentBox · {stage}",
        "",
        f"{status}。按已保存的有效记录核对了 {len(all_rows)}/{total} 次任务，覆盖 {len(spec['ids'])} 道题的实验计划。模型答题回合共 {sum(r['steps'] for r in all_rows)} 次，不含预热和未落盘请求。",
        "",
        "各组共用相同题目和顺序。整题以公开标签全部匹配为准，失败也计入分母。执行报错后答对只考察遇到执行错误的题目，不能单独用来衡量修复策略的因果效果。",
        "",
    ]
    if completed and all(row["usage_complete"] for row in all_rows):
        usage = sum(sum(row["usage"].values()) for row in all_rows)
        errors = sum(row["timeouts"] for row in all_rows)
        restarts = sum(row["kernel_restarts"] for row in all_rows)
        report.extend(
            [
                f"模型报告合计 {usage:,} 个输入与输出 token。执行超时 {errors} 次，记录到内核重启 {restarts} 次。",
                "",
            ]
        )
    if not completed:
        report += ["**进度快照**　未完成组只计算已经核实的前缀，暂不比较策略高低。", ""]
    report += [
        "|实验组|已核对|整题答对|子项答对|平均回合|平均 token|平均秒数|执行报错后答对|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    notes = []
    diagnostics = []
    _, _, audit = load(DATA)
    diff = set(audit["format_field_differences"]) & set(spec["ids"])
    checks = {}
    if spec["split"] == "tune":
        ref = reference()
        if ref["manifest"] != spec["manifest"]:
            raise ValueError("Mismatch between reference and study")
        checks = {c["id"]: list(c["independent"].items()) for c in ref["checks"]}
    for name, (folder, rows) in zip(NAMES, observed):
        if not rows:
            continue
        link = f"[{name}](../../eval/{folder.name}/per_question.jsonl)"
        count = len(rows)
        correct = sum(r["correct"] for r in rows)
        sub = ratio(sum(r["sub_correct"] for r in rows), sum(r["sub_total"] for r in rows))
        tokens = "未报告"
        if all(r["usage_complete"] for r in rows):
            tokens = f"{mean(sum(r['usage'].values()) for r in rows):.1f}"
        trigger, repaired = recovery(rows)
        report.append(
            f"|{link}|{count}/{len(spec['ids'])}|{correct}/{count}|{sub}|{mean(r['steps'] for r in rows):.2f}|{tokens}|{mean(r['elapsed'] for r in rows):.2f}|{ratio(len(repaired), len(trigger))}|"
        )
        failures = Counter(
            r["error"] if r["status"] == "failed" else "已返回但与标签不符"
            for r in rows
            if not r["correct"]
        )
        reasons = "，".join(f"{k} × {v}" for k, v in failures.most_common()) or "无"
        notes.append(f"* **{name}**　{reasons}。")
        traces = []
        extra = []
        for r in rows:
            trace = json.loads((folder / r["trace_path"]).read_bytes())
            if r["status"] == "succeeded" and not any(
                step.get("code") and step.get("status") == "ok" for step in trace["steps"]
            ):
                raise ValueError("Successful answer without a successful model cell")
            if r["id"] in checks:
                full = score(r["answer"] if r["status"] == "succeeded" else "", checks[r["id"]])[
                    "correct"
                ]
                extra.append((r["id"], full, r["correct"]))
            traces.append(trace)
        marked = sum(any(s.get("review_issue") for s in t["steps"]) for t in traces)
        unseen = "、".join(str(i) for i, full, raw in extra if raw and not full) or "无"
        fixed = (
            "、".join(f"[{i}](../../eval/{folder.name}/trace_{i}.json)" for i in repaired) or "无"
        )
        clean = [r for r in rows if r["id"] not in diff]
        diagnostics.append(
            f"|{name}|{sum(bool(r['format_corrections']) for r in rows)}|{marked}|{ratio(sum(r['correct'] for r in clean), len(clean))}|{ratio(sum(e[1] for e in extra), len(extra))}|{unseen}|{fixed}|"
        )
    report += [
        "",
        "## 未答对的原因",
        "",
        *notes,
        "",
        "## 逐题复核",
        "",
        f"本组题目中有 {len(diff)} 道题的题面和标签字段名集合不同。字段名相同的子集单列为诊断，不改变主指标。数值复核只覆盖调试集前五题，使用独立统计程序。告警仅指启发式输出检查，不代表所有计算错误。",
        "",
        "|实验组|格式纠正题数|告警题数|字段名相同子集答对|独立数值复核通过|仅公开标签通过的复核题号|执行报错后答对的轨迹|",
        "|---|---:|---:|---:|---:|---|---|",
        *diagnostics,
        "",
    ]
    if completed:
        report += [
            "[原始批次](batch.json) · [同题胜负与成本](paired.md) · [完整性核验](verified.md)",
            "",
        ]
    return "\n".join(report)


def main() -> None:
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch_id")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    info, observed = prefix(args.batch_id)
    folder = BATCH / args.batch_id
    complete = info["status"] == "completed" and not (folder / ".running").exists()
    if complete:
        verified = audit_batch(args.batch_id)
    body = describe(info, observed)
    if args.save:
        if complete:
            publish(folder / "verified.md", verified)
            publish(folder / "study.md", body)
        else:
            snapshot = datetime.now(timezone.utc).isoformat(timespec="seconds")
            publish(folder / "progress.md", body + f"\n快照时间 {snapshot}\n")
    print(body)


if __name__ == "__main__":
    main()
