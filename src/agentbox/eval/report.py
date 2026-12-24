"""Publish only completed results reconstructed from local question evidence."""

import argparse
from pathlib import Path

from .dabench import load
from .evidence import verify_run
from .splits import freeze


def display(value) -> str:
    return "TBD" if value is None else f"{value:.4g}"


def report(root: Path, data: Path = Path("data/dabench")) -> str:
    paths = sorted(root.glob("*/summary.json"))
    reports = []
    out = ["# DABench 开发集评测", "", "完整留出集与调试、抽样实验分开列出。缺失指标为 TBD。", ""]
    if paths:
        questions, labels, audit = load(data)
        split = freeze(data, list(questions), audit["manifest_sha256"])
        overlap = {questions[i]["file_name"] for i in split["test"]} & {
            questions[i]["file_name"] for i in split["tune"]
        }
        out.extend([f"按问题编号切分，两组共享 {len(overlap)} 张表。", ""])
        for path in paths:
            reports.append(verify_run(path.parent, split, questions, labels, data))
    for full, title in [(True, "完整留出集"), (False, "调试和抽样")]:
        out.extend(
            [
                f"## {title}",
                "",
                "|记录|切分|模型|上下文|报错反馈|步数上限|题数|ABQ|子题准确率|平均秒数|平均步数|输入 token|输出 token|报错题数|修复后正确率|格式纠正率|超时题数|内核重启|触顶比例|",
                "|" + "---|" * 19,
            ]
        )
        group = [r for r in reports if r["full_holdout"] == full]
        for r in group:
            cfg = r["config"]
            name = r["run_id"]
            info = [
                f"[{name}]({name}/summary.json)",
                cfg["split"],
                cfg["llm_model"].replace("|", " "),
                cfg["context_strategy"],
                str(cfg["error_feedback"]),
                str(cfg["max_steps"]),
            ]
            values = [
                r["n"],
                r["abq"],
                r["sub_accuracy"],
                r["mean_seconds"],
                r["mean_steps"],
                r["mean_tokens"]["prompt_tokens"],
                r["mean_tokens"]["completion_tokens"],
                r["error_cases"],
                r["recovery"],
                r["format_fix_rate"],
                r["timeout_questions"],
                r["kernel_restarts"],
                r["max_steps_rate"],
            ]
            out.append("|" + "|".join(info + [display(v) for v in values]) + "|")
        if not group:
            out.append("|TBD" + "|" * 19)
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/dabench"))
    args = parser.parse_args()
    dest = Path("results/eval")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "comparison.md").write_text(report(dest, args.data), encoding="utf8")
