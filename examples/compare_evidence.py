"""Recompute the paired check-policy study with the standard library alone.

Use --batch only on the measurement machine, with frozen inputs and complete
traces. The default reads an anonymous, paired export without prompts or code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
MODES = {"auto": "默认核对", "strict": "强制核对"}
OUTCOMES = {"execution_matched", "format_checked_only", "unverified"}
RETRIES = {"evidence_mismatch", "evidence_missing"}
FAILURES = RETRIES | {
    "invalid_file",
    "preview_failed",
    "duplicate_headers",
    "token_budget",
    "invalid_action",
    "invalid_format",
    "unresolved_review",
    "no_successful_execution",
    "repeat_limit",
    "retry_guard_limit",
    "unresolved_retry",
    "kernel_restarted",
    "interrupted",
    "max_steps",
}


def export(batch: str) -> dict:
    """Require the original batch and rerun its integrity, scoring and pairing checks."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_batch import BATCH, OUT, audit_batch, plan

    from agentbox.eval.dabench import load
    from agentbox.eval.evidence import read_metadata, verified_rows

    audit_batch(batch)
    meta = json.loads((BATCH / batch / "batch.json").read_text("utf8"))
    spec, (split, q, labels, data) = plan("evidence")
    if meta["plan"] != spec:
        raise ValueError("Expected the paired check-policy study")
    _, _, audit = load(data)
    different = set(audit["format_field_differences"])
    groups = {}
    configs = []
    for mode, name in zip(MODES, meta["runs"], strict=True):
        path = OUT / name
        frozen = read_metadata(path, split)
        cfg = frozen["config"]
        if any(cfg[key] != value for key, value in meta["source"].items()):
            raise ValueError("Source hashes differ from batch")
        configs.append(frozen["configuration_sha256"])
        rows = []
        for result in verified_rows(path, frozen, q, labels, data):
            trace = json.loads((path / result["trace_path"]).read_text("utf8"))
            retries = [
                e["data"]["reason"] for e in trace["events"] if e["type"] == "evidence_correction"
            ]
            if not result["usage_complete"]:
                raise ValueError("Provider did not report complete token counts")
            rows.append(
                {
                    "matched": result["correct"],
                    "verification": result["verification"],
                    "error": result["error"],
                    "retry": retries[0] if retries else None,
                    "turns": result["steps"],
                    "tokens": sum(result["usage"].values()),
                }
            )
        groups[mode] = rows
    return {
        "batch": batch,
        "split": "tune",
        "model": spec["model"],
        "seed": spec["seed"],
        "config_sha256": configs,
        "source": meta["source"],
        "pairs": [
            {"auto": auto, "strict": strict, "aligned": qid not in different}
            for qid, auto, strict in zip(spec["ids"], groups["auto"], groups["strict"], strict=True)
        ],
    }


def analyze(doc: dict) -> dict:
    pairs = doc["pairs"]
    if doc["split"] != "tune" or len(pairs) != 50:
        raise ValueError("Expected the frozen 50-question tune split")
    if any(type(p["aligned"]) is not bool for p in pairs):
        raise ValueError("Invalid field alignment flag")
    stats = {}
    for mode in MODES:
        rows = [p[mode] for p in pairs]
        for row in rows:
            if (
                type(row["matched"]) is not bool
                or row["verification"] not in OUTCOMES
                or (row["error"] is not None and row["error"] not in FAILURES)
                or (row["verification"] == "unverified") != (row["error"] is not None)
                or (row["retry"] is not None and row["retry"] not in RETRIES)
                or (mode == "auto" and row["retry"] == "evidence_missing")
                or (row["verification"] == "unverified" and row["matched"])
                or (
                    row["verification"] == "format_checked_only"
                    and (mode == "strict" or row["retry"])
                )
                or any(type(row[k]) is not int or row[k] < 0 for k in ("tokens", "turns"))
            ):
                raise ValueError("Invalid anonymous result")
        checked = [r for r in rows if r["verification"] == "execution_matched"]
        retries = Counter(r["retry"] for r in rows if r["retry"])
        stats[mode] = {
            "hits": sum(r["matched"] for r in rows),
            "checked": len(checked),
            "checked_misses": sum(not r["matched"] for r in checked),
            "format_only": sum(r["verification"] == "format_checked_only" for r in rows),
            "format_hits": sum(
                r["verification"] == "format_checked_only" and r["matched"] for r in rows
            ),
            "failed": sum(r["verification"] == "unverified" for r in rows),
            "failures": dict(sorted(Counter(r["error"] for r in rows if r["error"]).items())),
            "missing": retries["evidence_missing"],
            "mismatch": retries["evidence_mismatch"],
            "recovered": sum(bool(r["retry"]) and r["matched"] for r in rows),
            "turns": mean(r["turns"] for r in rows),
            "tokens": mean(r["tokens"] for r in rows),
        }
    wins = sum(p["strict"]["matched"] and not p["auto"]["matched"] for p in pairs)
    losses = sum(p["auto"]["matched"] and not p["strict"]["matched"] for p in pairs)
    both = stats["auto"]["hits"] - losses
    return {
        **stats,
        "wins": wins,
        "losses": losses,
        "ties": len(pairs) - wins - losses,
        "both": both,
        "neither": len(pairs) - wins - losses - both,
    }


def outcome(row: dict) -> str:
    if row["error"]:
        return f"失败 `{row['error']}`"
    basis = "执行一致" if row["verification"] == "execution_matched" else "仅格式"
    return basis + ("，匹配" if row["matched"] else "，未匹配")


def render(doc: dict) -> str:
    stats = analyze(doc)
    lines = [
        "# DABench 调试集上的回答核对实验",
        "",
        f"同一批 50 题分别使用默认和强制核对。模型为 {doc['model']}，切分种子为 {doc['seed']}。"
        "强制模式同时改变提示要求和提交条件。两组均启用执行反馈，每题最多 10 轮。",
        "",
        "|模式|整题匹配|与执行输出一致|其中未匹配标签|只验格式|任务失败|平均轮数|平均 token|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, name in MODES.items():
        s = stats[mode]
        lines.append(
            f"|{name}|{s['hits']}/50|{s['checked']}|{s['checked_misses']}|{s['format_only']}|"
            f"{s['failed']}|{s['turns']:.2f}|{s['tokens']:.1f}|"
        )
    lines.extend(
        [
            "",
            f"同题配对后，仅强制模式答对 {stats['wins']} 题，仅默认模式答对 {stats['losses']} 题。"
            f"两组都匹配 {stats['both']} 题，都未匹配 {stats['neither']} 题。所有失败均保留在分母中。",
            "",
            "|模式|缺少依据触发纠正|转述不符触发纠正|纠正后整题匹配|",
            "|---|---:|---:|---:|",
        ]
    )
    for mode, name in MODES.items():
        s = stats[mode]
        retries = s["missing"] + s["mismatch"]
        recovery = f"{s['recovered']}/{retries}" if retries else "无触发"
        lines.append(f"|{name}|{s['missing']}|{s['mismatch']}|{recovery}|")
    lines += ["", "## 交付与失败", ""]
    for mode, name in MODES.items():
        s = stats[mode]
        info = "、".join(f"`{k}` {v} 题" for k, v in s["failures"].items())
        delivered = s["checked"] + s["format_only"]
        detail = (
            f"仅核对格式的 {s['format_only']} 题里有 {s['format_hits']} 题匹配标签。"
            if s["format_only"]
            else ""
        )
        lines.append(f"- {name}交付 {delivered} 题。{detail}" + (info + "。" if info else ""))
    changes = [
        (i, p)
        for i, p in enumerate(doc["pairs"], 1)
        if p["auto"]["matched"] != p["strict"]["matched"]
        or p["auto"]["verification"] == "format_checked_only"
        or p["auto"]["retry"]
        or p["strict"]["retry"]
    ]
    if changes:
        lines += [
            "",
            "## 逐题对照",
            "",
            "只列得分变化、默认组只验格式或任一组触发纠正的题。序号按本批次顺序从 1 起算。"
            "纠正原因、模型轮数和 token 均按默认组、强制组的顺序展示。未触发用横线表示。",
            "",
            "|序号|默认核对|强制核对|纠正原因|轮数|token|",
            "|---:|---|---|---|---:|---:|",
        ]
        for i, pair in changes:
            left, right = pair["auto"], pair["strict"]
            why = " / ".join(r["retry"] or "—" for r in (left, right))
            lines.append(
                f"|{i}|{outcome(left)}|{outcome(right)}|{why}|"
                f"{left['turns']} / {right['turns']}|{left['tokens']} / {right['tokens']}|"
            )
    lines.extend(
        [
            "",
            "## 题面字段与标签",
            "",
            "沿用数据加载器的检查，比较题面格式里识别到的字段名和公开标签字段名。"
            "下表是事后分组检查，保留所有题目的原始分数。名称不同可能源于格式识别或标注范围，不能直接判定标签错误。",
            "",
            "|字段名集合|题数|默认组匹配|强制组匹配|",
            "|---|---:|---:|---:|",
        ]
    )
    for flag, name in [(True, "一致"), (False, "不同")]:
        subset = [pair for pair in doc["pairs"] if pair["aligned"] == flag]
        hits = [sum(pair[m]["matched"] for pair in subset) for m in MODES]
        lines.append(f"|{name}|{len(subset)}|{hits[0]}|{hits[1]}|")
    lines.extend(
        [
            "",
            "## 如何解读",
            "",
            "“与执行输出一致”只检查最后一次有效 Python 输出和答案是否逐字段相同。"
            "“整题匹配”要求命中全部公开标签。前者不能发现选错列、用错统计方法等错误，公开标签本身也有局限。",
            "",
            "本实验未使用销售表示例的独立复算规则。样本为公开开发集的调试题，每个设置运行一次。"
            "该数据不能替代内部留出评测，无法独立估计提示修改或纠正机制的因果效应。"
            "同机还有其他测试运行，耗时未用于本次比较。",
            "",
            f"本地批次为 `{doc['batch']}`。运行 `python examples/compare_evidence.py` 可从"
            "[脱敏计数](evidence-scores.json)重新计算表格。复算不读取题文、代码或参考答案。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", help="Verify a completed local batch and export anonymous counts"
    )
    args = parser.parse_args()
    if args.batch:
        os.chdir(ROOT)
        doc = export(args.batch)
        output = ROOT / "results/experiments" / args.batch
        report = render(doc)
        (output / "evidence-scores.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), "utf8"
        )
        (output / "evidence-study.md").write_text(report, "utf8")
    else:
        report = render(json.loads((ROOT / "docs/evidence-scores.json").read_text("utf8")))
    print(report, end="")


if __name__ == "__main__":
    main()
