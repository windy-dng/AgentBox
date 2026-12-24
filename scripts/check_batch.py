"""Offline verification of completed local runs; no service or model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from run_dabench import BATCH, DATA, ID, OUT, ROOT, plan

from agentbox.eval.evidence import digest, verified_rows, verify_run
from agentbox.eval.paired import paired_report
from agentbox.eval.runner import publish
from agentbox.eval.scorer import score


def audit_batch(batch_id: str) -> str:
    if not re.fullmatch(ID, batch_id):
        raise ValueError("Expected an exact experiment ID")
    folder = BATCH / batch_id
    if folder.is_symlink() or (folder / ".running").exists():
        raise ValueError("Experiment not available for verification")
    info = json.loads((folder / "batch.json").read_text("utf8"))
    spec, inputs = plan(info["plan"]["stage"])
    runs = info["runs"]
    if (
        info["id"] != folder.name
        or info["status"] != "completed"
        or info["cleanup"] != "completed"
        or info["plan"] != spec
        or info["binding"] != digest(dict(plan=spec, runs=runs))
        or len(runs) != len(spec["groups"])
        or len(set(runs)) != len(runs)
        or not all(re.fullmatch(ID, n) for n in runs)
    ):
        raise ValueError("Unfinished or inconsistent batch")
    paths = [OUT / n for n in runs]
    if paired_report(paths, DATA) != (folder / "paired.md").read_text("utf8"):
        raise ValueError("Paired report changed")
    out = [
        "# 逐题复核",
        "",
        f"已复核 {len(paths)} 组，每组 {len(spec['ids'])} 题。容器清理由本地启动器记录。模型回合数仅统计已入账的题目，不含预热和中断前未写入的请求。",
        "",
    ]
    checks = {}
    if spec["stage"] == "pilot":
        ref = json.loads(Path("results/eval-probes/pilot-reference.json").read_text("utf8"))
        if (
            ref["manifest"] != spec["manifest"]
            or ref["kind"] != "independent_reference_only"
            or ref["script_sha256"]
            != hashlib.sha256(Path("scripts/audit_pilot.py").read_bytes()).hexdigest()
            or [r["id"] for r in ref["checks"]] != spec["ids"]
        ):
            raise ValueError("Reference mismatch")
        for r in ref["checks"]:
            if dict(inputs[2][r["id"]]) != r["public_labels"] or r["disagreements"]:
                raise ValueError("Inspect independent reference before comparison")
            checks[r["id"]] = r["independent"]
        out += [
            "附加复核对比题面全部数值字段，包含公开标签漏掉的字段。此处不改动基准 ABQ，也不评价自然语言说明或计算方法。",
            "",
        ]
    out += [
        "|组别|模型回合|触发执行错误的题号|公开标签整题答对数|附加复核答对数|两种判断不同的题号|",
        "|---|---:|---|---:|---:|---|",
    ]
    _, q, labels, data = inputs
    for variant, path in zip(spec["groups"], paths, strict=True):
        meta = verify_run(path, *inputs)
        cfg = meta["config"]
        if (
            cfg["ids"] != spec["ids"]
            or cfg["llm_model"] != spec["model"]
            or cfg["split"] != spec["split"]
            or cfg["serving"] != info["environment"]["serving"]
            or cfg["sandbox_image"] != info["environment"]["image"]
            or any(cfg[k] != v for k, v in variant.items())
        ):
            raise ValueError("Run is not a member of this batch")
        rows = verified_rows(path, meta, q, labels, data)
        err = [str(r["id"]) for r in rows if r["execution_errors"]]
        diff = []
        passed = 0
        for row in rows:
            trace = json.loads((path / row["trace_path"]).read_text("utf8"))
            if row["status"] == "succeeded" and not any(
                s.get("code") and s.get("status") == "ok" for s in trace["steps"]
            ):
                raise ValueError("No successful model-issued execution")
            if checks:
                gold = list(checks[row["id"]].items())
                correct = score(row["answer"] if row["status"] == "succeeded" else "", gold)[
                    "correct"
                ]
                passed += int(correct)
                if correct != row["correct"]:
                    diff.append(str(row["id"]))
        count = sum(r["correct"] for r in rows)
        turns = sum(r["steps"] for r in rows)
        out.append(
            f"|[{path.name}](../../eval/{path.name}/summary.json)|{turns}|{'、'.join(err) or '无'}|{count}|{passed if checks else '未做'}|{('、'.join(diff) or '无') if checks else '未做'}|"
        )
    return "\n".join(out + [""])


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch_id", nargs="?")
    args = p.parse_args()
    if not args.batch_id:
        candidates = sorted(BATCH.glob("*/batch.json"))
        if not candidates:
            p.error("No experiment yet")
        args.batch_id = candidates[-1].parent.name
    body = audit_batch(args.batch_id)
    publish(BATCH / args.batch_id / "verified.md", body)
    print(body)
