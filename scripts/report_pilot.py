"""Produce the immutable v1.1 pilot comparison from the four local trajectories."""

import json
import os
from datetime import datetime
from statistics import mean

from check_batch import audit_batch
from run_dabench import BATCH, OUT, ROOT, publish

from agentbox.eval.scorer import score

PILOT = "20261223T102938.982323Z"


def report() -> str:
    os.chdir(ROOT)
    folder = BATCH / PILOT
    audit_batch(PILOT)
    info = json.loads((folder / "batch.json").read_bytes())
    ref = json.loads((ROOT / "results/eval-probes/pilot-reference.json").read_bytes())
    fields = {r["id"]: list(r["independent"].items()) for r in ref["checks"]}
    names = ["结构化 CodeAct", "单次生成", "隐藏错误详情", "完整观察"]
    results = []
    calls = 0
    all_rows = []
    durations = []
    for name, run in zip(names, info["runs"], strict=True):
        path = OUT / run
        summary = json.loads((path / "summary.json").read_bytes())
        if summary["config"]["prompt_version"] != "agentbox-codeact-v1.1":
            raise ValueError("Unexpected pilot version")
        with (path / "per_question.jsonl").open(encoding="utf8") as file:
            rows = [json.loads(line) for line in file]
        all_rows.append(rows)
        durations.extend(r["elapsed"] for r in rows)
        n = len(rows)
        turns = sum(r["steps"] for r in rows)
        calls += turns
        extra = sum(
            score(r["answer"] if r["status"] == "succeeded" else "", fields[r["id"]])["correct"]
            for r in rows
        )
        tokens = sum(summary["mean_tokens"].values())
        results.append(
            f"|[{name}](../../eval/{run}/summary.json)|{sum(r['correct'] for r in rows)}/{n}|{extra}/{n}|{turns}|{summary['mean_seconds']:.2f}|{tokens:.1f}|"
        )
    count = info["last_process_inference"]
    if count["completed"] != calls + 1 or count["attempted"] != count["completed"]:
        raise ValueError("Inference calls disagree")
    elapsed = (
        datetime.strptime(info["updated_at"], "%Y%m%dT%H%M%S.%fZ")
        - datetime.strptime(PILOT, "%Y%m%dT%H%M%S.%fZ")
    ).total_seconds()
    errors = sum(bool(r["execution_errors"]) for rows in all_rows for r in rows)
    details = []
    for i, items in zip(info["plan"]["ids"], zip(*all_rows, strict=True), strict=True):
        states = []
        for row in items:
            if row["id"] != i:
                raise ValueError("ID mismatch")
            strict = score(row["answer"], fields[i])["correct"]
            states.append(
                row["error"]
                or (
                    "全部数值匹配"
                    if strict
                    else ("仅公开标签匹配" if row["correct"] else "与标签不符")
                )
            )
        details.append("|" + str(i) + "|" + "|".join(states) + "|")
    return "\n".join(
        [
            "# AgentBox 本地 Qwen 与 Docker 实测",
            "",
            f"使用 Qwen2.5-Coder 7B Q4_K_M 和断网 IPython 沙箱。四组各运行同样的五道调试题，合计 {len(durations)} 次任务。答题调用 {calls} 次，另有一次预热。启动器报告清理完成。整批用时约 {elapsed / 60:.1f} 分钟。",
            "",
            "|组别|公开标签整题正确|题面全部数值正确|答题回合|平均每题秒数|平均每题输入加输出 token|",
            "|---|---:|---:|---:|---:|---:|",
            *results,
            "",
            "附加检查仅核对数值，无法证明推理、代码或解释全部正确。耗时从建立会话开始，到模型结束作答为止。",
            "",
            "|题号|" + "|".join(names) + "|",
            "|---|---|---|---|---|",
            *details,
            "",
            f"本次有 {errors} 次任务遇到记录在案的执行错误。没有触发详细错误反馈的条件，无法估计修复率。完整观察只在 425 多答对一道，样本不足以选出普遍更优的上下文方案。",
            "",
            "## 三条可追溯的问题",
            "",
            "* [425 的轨迹](../../eval/20261223T102939.070356Z/trace_425.json)显示代码已输出 24，第二轮动作无法解析。旧版未保存被拒的原文，无法推断具体格式问题。",
            "* [214 的轨迹](../../eval/20261223T102939.070356Z/trace_214.json)按来源列的显示名称筛选后样本为空，相关系数成为 NaN。独立复算按表内实际的来源标识筛选。",
            "* [249 的轨迹](../../eval/20261223T102939.070356Z/trace_249.json)中两次调用相关系数函数，将 0.5774 误作 p 值。公开标签仅检查相关系数 0.58。按双侧 Pearson 检验复算，p 值约为 2.35 × 10⁻³¹，按题面四位小数显示为 0.0000。四组都被公开标签判对，附加检查均不通过。",
            "",
            f"如按本批平均每次任务 {mean(durations):.2f} 秒线性估计，350 次任务约需 {mean(durations) * 350 / 60:.0f} 分钟。仅供安排时间，任务难度、推理步数和硬件负载都会改变实际用时。",
            "",
            "[批次元数据](batch.json) · [配对消融](paired.md) · [复核](verified.md) · [独立计算](../../eval-probes/pilot-reference.json)",
            "",
        ]
    )


if __name__ == "__main__":
    body = report()
    publish(BATCH / PILOT / "pilot.md", body)
    print(body)
