"""Render only numeric observations found in actual benchmark files."""

import json
from pathlib import Path

from .envinfo import ROOT


def render(inputs: list[Path]) -> str:
    lines = [
        "# AgentBox 本地压测",
        "",
        "缺失或证据不足的指标保留 TBD。每行记录三轮观测的中位数。",
        "",
        "| 结果文件 | 配置 | 观测项 | 中位数 |",
        "|---|---|---|---:|",
    ]
    for file in inputs:
        item = json.loads(file.read_text(encoding="utf-8"))
        for i, case in enumerate(item["cases"]):
            config = item["env"]["config"]
            text = f"group={i + 1}, concurrency={case.get('concurrency', '-')}, pool={config.get('POOL_ENABLED', '?')}, admission={config.get('ADMISSION_ENABLED', '?')}"
            for key, value in case["median"].items():
                shown = "TBD" if value is None else f"{value:.5g}"
                lines.append(f"| {file.name} | {text} | {key} | {shown} |")
        for key in ("saturation", "p99_degradation"):
            if key in item:
                v = item[key]
                lines.append(f"| {file.name} | 跨组 | {key} | {'TBD' if v is None else v} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    folder = ROOT / "results" / "bench"
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise SystemExit("No benchmark results. No report generated.")
    from .acceptance import STAGES
    from .acceptance import render as acceptance_report

    classic, local = [], []
    for path in paths:
        obj = json.loads(path.read_bytes())
        if obj.get("stage") in STAGES:
            local.append(path)
        elif "cases" in obj:
            classic.append(path)
    if classic:
        (folder / "report.md").write_text(render(classic), encoding="utf-8")
    if local:
        (folder / "acceptance.md").write_text(acceptance_report(local), encoding="utf-8")


if __name__ == "__main__":
    main()
