"""Pair completed DABench runs after rechecking local evidence."""

from collections import Counter
from pathlib import Path

from .dabench import load
from .evidence import digest, verified_rows, verify_run
from .report import display
from .splits import freeze

FACTORS = {
    "protocol",
    "context_strategy",
    "error_feedback",
    "repeat_limit",
    "require_evidence",
    "max_steps",
    "llm_model",
}


def _cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "｜").replace("<", "&lt;")


def _factor(base: dict, variant: dict) -> str:
    if base.keys() != variant.keys():
        raise ValueError("Different sets of frozen configuration keys")
    changed = [k for k in base if digest({k: base[k]}) != digest({k: variant[k]})]
    if len(changed) != 1 or changed[0] not in FACTORS:
        raise ValueError("Expected exactly one allowed factor to change against the baseline")
    key = changed[0]
    return f"{key} · {_cell(base[key])} → {_cell(variant[key])}"


def _summary_row(name: str, r: dict, rows: list[dict]) -> str:
    tokens = r["mean_tokens"]
    reasons = Counter(
        str(row["error"]) if row["status"] == "failed" else "与标签不符"
        for row in rows
        if not row["correct"]
    )
    errors = "、".join(f"{_cell(k)} × {v}" for k, v in reasons.most_common()) or "无"
    values = [
        sum(row["steps"] for row in rows),
        r["abq"],
        r["sub_accuracy"],
        r["mean_steps"],
        tokens["prompt_tokens"],
        tokens["completion_tokens"],
        r["mean_seconds"],
        r["error_cases"],
        r["recovery"],
        r["failed"],
    ]
    return "|" + "|".join([name, *map(display, values), errors]) + "|"


def paired_report(folders: list[Path], data: Path) -> str:
    if len(folders) < 2:
        raise ValueError("Need a baseline and at least one variant")
    questions, labels, audit = load(data)
    split = freeze(data, list(questions), audit["manifest_sha256"])
    runs = []
    seen = set()
    for folder in folders:
        if (folder / ".running").exists():
            raise ValueError("Run still active")
        result = verify_run(folder, split, questions, labels, data)
        config = result["config"]
        rows = verified_rows(folder, result, questions, labels, data)
        if (
            config.get("protocol") not in ("codeact", "single_pass")
            or config.get("scripted")
            or result.get("scripted")
            or "scripted" in config["llm_model"].casefold()
            or not any(row["steps"] > 0 for row in rows)
            or (config["protocol"] == "single_pass" and any(row["steps"] > 1 for row in rows))
        ):
            raise ValueError("Expected non-scripted protocol with model turns")
        if result["run_id"] in seen:
            raise ValueError("Duplicate run identifier")
        seen.add(result["run_id"])
        runs.append((result, rows))
    base, reference = runs[0]
    cfg = base["config"]
    sample = (
        "完整留出集"
        if base["full_holdout"]
        else ("调试集" if cfg["split"] == "tune" else "留出集抽样")
    )
    shared = {questions[i]["file_name"] for i in split["test"]} & {
        questions[i]["file_name"] for i in split["tune"]
    }
    conflicts = sorted(set(cfg["ids"]) & set(audit["format_field_differences"]))
    out = [
        "# DABench 开发集同题消融",
        "",
        f"本轮使用{sample}，共 {base['n']} 题。调试集和留出集共享 {len(shared)} 张表。未使用官方测试集。",
        "",
        f"基线模型 {_cell(cfg['llm_model'])}，协议 {_cell(cfg['protocol'])}，上下文 {_cell(cfg['context_strategy'])}，错误反馈 {_cell(cfg['error_feedback'])}，最多 {cfg['max_steps']} 步。",
        "",
        f"题面和标签字段名集合不同的题号为 {conflicts}。保留原评分，需单独核查。",
        "",
        "|运行|模型回合数|整题准确率 ABQ|子题准确率|平均步数|平均输入 token|平均输出 token|平均秒数|报错题数|报错后答对率|运行失败题数|未答对原因|",
        "|" + "---|" * 12,
        _summary_row("基线 " + _cell(base["run_id"]), base, reference),
    ]
    pairs = [
        "",
        "下表以变体为主语。胜指变体整题答对、基线未答对，负相反，平包含同对和同错。差值为变体减基线。",
        "",
        "|变体|改动|ABQ 差值（百分点）|胜|负|平|胜题号|负题号|",
        "|" + "---|" * 8,
    ]
    for result, rows in runs[1:]:
        change = _factor(cfg, result["config"])
        name = _cell(result["run_id"])
        out.append(_summary_row(name, result, rows))
        won, lost = [], []
        for before, after in zip(reference, rows, strict=True):
            if before["correct"] != after["correct"]:
                (won if after["correct"] else lost).append(str(after["id"]))
        tied = len(rows) - len(won) - len(lost)
        delta = (len(won) - len(lost)) * 100 / len(rows)
        pairs.append(
            f"|{name}|{change}|{delta:+.2f}|{len(won)}|{len(lost)}|{tied}|{'、'.join(won) or '无'}|{'、'.join(lost) or '无'}|"
        )
    return "\n".join(
        [
            *out,
            *pairs,
            "",
            "失败题保留在分母中。报错后答对率只看发生执行错误的题，缺少用量或分母为空时对应指标为 TBD。单次生成和多轮执行的协议差异包含提示和回答方式的影响。证据校验仅检查本地文件的一致性，无法独立验证模型身份。",
            "",
        ]
    )
