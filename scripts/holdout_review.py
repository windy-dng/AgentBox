"""Offline checks and secondary diagnostics for the frozen public v1.2 holdout."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run_dabench import BATCH, plan
from study_report import NAMES

TUNE = "20261223T112445.405076Z"
PLAN = BATCH / TUNE / "holdout-plan.json"
# Equal to the file in the pre-run tuning ZIP, not generated from holdout outcomes.
PLAN_SHA = "b0205c138e393c45894fd76d552839f305c49cd9396406208bf30394cc013419"


def check_freeze(info: dict, groups: list[tuple[Path, list[dict]]]) -> None:
    if PLAN.is_symlink() or not PLAN.is_file():
        raise ValueError("Missing original holdout plan")
    data = PLAN.read_bytes()
    if hashlib.sha256(data).hexdigest() != PLAN_SHA:
        raise ValueError("Original holdout plan changed")
    old = json.loads(data)
    observed = [
        json.loads((folder / "frozen.json").read_bytes())["configuration_sha256"]
        for folder, _ in groups
    ]
    if (
        old["tune_batch"] != TUNE
        or info["plan"] != old["protocols"]
        or info["environment"] != old["environment"]
        or info["source"] != old["source"]
        or [folder.name for folder, _ in groups] != info["runs"][: len(groups)]
        or observed != old["expected_configuration_sha256"][: len(groups)]
        or (info["status"] == "completed" and len(groups) != len(old["protocols"]["groups"]))
    ):
        raise ValueError("Holdout differs from the tuning plan")


def partition(split: dict, questions: dict) -> tuple[list[int], list[int]]:
    tune, test = split["tune"], split["test"]
    if set(tune) & set(test) or len(set(test)) != len(test):
        raise ValueError("Overlapping or duplicate question IDs")
    seen = {questions[i]["file_name"] for i in tune}
    shared = [i for i in test if questions[i]["file_name"] in seen]
    fresh = [i for i in test if questions[i]["file_name"] not in seen]
    return shared, fresh


def paired(a: dict[int, bool], b: dict[int, bool], ids: list[int]) -> tuple[int, int, int, int]:
    """A only, B only, both correct, neither."""
    outcomes = [0, 0, 0, 0]
    for i in ids:
        index = {(True, False): 0, (False, True): 1, (True, True): 2, (False, False): 3}
        outcomes[index[a[i], b[i]]] += 1
    return tuple(outcomes)


def sensitivity(
    a: dict[int, bool], b: dict[int, bool], ids: list[int], q: dict
) -> tuple[float, float]:
    """Resample entire CSVs with replacement, retaining paired answers and group sizes."""
    by_table = defaultdict(list)
    for i in ids:
        by_table[q[i]["file_name"]].append(int(a[i]) - int(b[i]))
    if not by_table:
        raise ValueError("Empty subset")
    blocks = [(sum(v), len(v)) for _, v in sorted(by_table.items())]
    rng = random.Random(20261213)
    diffs = []
    for _ in range(10000):
        sample = rng.choices(blocks, k=len(blocks))
        diffs.append(100 * sum(d for d, _ in sample) / sum(n for _, n in sample))
    diffs.sort()
    return diffs[249], diffs[9749]


REFERENCE = Path("results/eval-probes/holdout-reference.json")


def field_issues(answer: str, expected: dict, variants: dict) -> list[str]:
    """Diagnostic only. Allow one pair of quotes, not invented or missing fields."""
    fields = {}
    for key, value in re.findall(r"@(\w+)\[([^\]]*)\]", answer):
        if key in fields:
            return ["重复字段"]
        text = value.strip()
        if len(text) >= 2 and text[:1] in ("'", '"') and text[:1] == text[-1:]:
            text = text[1:-1]
        fields[key] = text

    def same(value: str, target: str) -> bool:
        if value == target:
            return True
        try:
            return Decimal(value) == Decimal(target)
        except InvalidOperation:
            return False

    issues = []
    for key, target in expected.items():
        if key not in fields:
            issues.append("缺 " + key)
        elif isinstance(target, list):
            parts = [x.strip() for x in fields[key].split(",")]
            good = sum(same(v, t) for v, t in zip(parts, target))
            if len(parts) != len(target) or good != len(target):
                issues.append(f"年均值匹配 {good}/{len(target)}，返回 {len(parts)} 项")
        elif not any(same(fields[key], t) for t in [target, *variants.get(key, [])]):
            issues.append(key)
    return issues


def sample_review(info: dict, groups: list[tuple[Path, list[dict]]]) -> str:
    ref = json.loads(REFERENCE.read_bytes())
    if (
        ref["kind"] != "independent_holdout_reference"
        or ref["manifest"] != info["plan"]["manifest"]
        or ref["script_sha256"]
        != hashlib.sha256(Path("scripts/audit_holdout.py").read_bytes()).hexdigest()
    ):
        raise ValueError("Independent reference does not match")
    diag = ref["diagnostics"]
    variants = {
        419: {"p_value": [format(diag["419_p_welch"], ".4f")]},
        14: {"price_range_median": [format(Decimal(diag["14_median_decimal"]), ".2f")]},
    }
    keys = [i for subset in ref["selection"] for i in subset]
    lines = [
        "# 六题独立复算与公开标签对照",
        "",
        "按固定题序，取调试用过的表和未用过的表各前三题。用[另写的统计程序](../../../scripts/audit_holdout.py)直接读取公开 CSV，未调用模型或在宿主机执行模型代码。[数值与版本](../../eval-probes/holdout-reference.json)可供回查。",
        "",
        "下表每格为「公开标签 / 复算字段」，✓ 表示通过。复算允许字符串外一对引号，数值按题目要求的精度比较，要求数组长度和次序相符。只检查输出数值和类别，不证明分析方法正确。额外核对不改动整组评分。",
        "",
        "|组别|" + "|".join(map(str, keys)) + "|",
        "|---|" + "---|" * len(keys),
    ]
    notes = []
    for name, (folder, rows) in zip(NAMES, groups, strict=True):
        by_id = {r["id"]: r for r in rows}
        cells = []
        for i in keys:
            r = by_id[i]
            issues = (
                field_issues(r["answer"], ref["references"][str(i)], variants.get(i, {}))
                if r["status"] == "succeeded"
                else ["未交付答案"]
            )
            raw = "✓" if r["correct"] else "×"
            independent = "×" if issues else "✓"
            cells.append(f"[{raw} / {independent}](../../eval/{folder.name}/trace_{i}.json)")
            if issues or not r["correct"]:
                why = "、".join(issues) if issues else "复算字段符合要求，公开标签未通过"
                notes.append(f"* {name}，第 {i} 题，{why}。")
        lines.append("|" + name + "|" + "|".join(cells) + "|")
    lines.extend(
        [
            "",
            "## 核对口径",
            "",
            f"* 14 题使用样本标准差。中位数以浮点数计算为 {diag['14_median_float']}，以十进制计算为 {diag['14_median_decimal']}。额外检查接受 15.67 和 15.68。",
            "* 354 题按约束将 IsAlone 加 2。35 题按绝对 Z 分数大于 3 计数。",
            "* 428 题按 2000 至 2010 年的顺序核对 11 个均值，并做单因素方差分析。公开标签只校验 p 值和显著性类别。",
            "* 550 题用中位数处理缺失，按列缩放，再检查七列的偏度和峰度。公开标签值含双引号。额外检查同时接受无引号的对应类别。",
            f"* 419 题未指定方差假设。等方差双样本 t 检验得到 {diag['419_p_equal_var']:.4f}，Welch 检验为 {diag['419_p_welch']:.4f}，两者结论相同。公开标签只接受后者，额外检查接受两者。",
            "",
            "## 未通过项目",
            "",
            *(notes or ["无。"]),
            "",
        ]
    )
    return "\n".join(lines)


def review(info: dict, groups: list[tuple[Path, list[dict]]]) -> str:
    check_freeze(info, groups)
    spec, (split, q, _, _) = plan("holdout")
    ids = spec["ids"]
    if info["status"] != "completed" or any([r["id"] for r in rows] != ids for _, rows in groups):
        raise ValueError("Incomplete question records")
    shared, fresh = partition(split, q)
    data = [{r["id"]: r["correct"] for r in rows} for _, rows in groups]
    lines = [
        "# 预存配置核对与按数据表复核",
        "",
        f"[调试结束时保存的计划](../{TUNE}/holdout-plan.json)和当前运行的七组配置摘要、题号及顺序、模型、镜像、Agent 与评分代码摘要一致。原计划 SHA-256 为 \x60{PLAN_SHA}\x60。",
        "",
        "主比较为结构化 CodeAct 与单次生成，次比较为有无错误详情。其余变体及下面的分表结果和重抽样只作探索。所有题均按公开标签计分，执行失败也计入分母。",
        "",
        "|范围|数据表数|题数|" + "|".join(NAMES) + "|",
        "|---|---:|---:|" + "---:|" * len(NAMES),
    ]
    subsets = [("全部", ids), ("调试用过的表", shared), ("调试未用的表", fresh)]
    for label, subset in subsets:
        n = len(subset)
        if not n:
            continue
        scores = [sum(result[i] for i in subset) for result in data]
        lines.append(
            f"|{label}|{len({q[i]['file_name'] for i in subset})}|{n}|"
            + "|".join(f"{v}/{n} ({v / n:.1%})" for v in scores)
            + "|"
        )
    lines += [
        "",
        "表是否重叠按公开 CSV 文件名划分，未验证模型预训练时是否见过数据。题号没有重叠。",
        "",
        "## 同题比较",
        "",
        "差值的方向统一为结构化 CodeAct 减去对照组。正值表示结构化组多答对。与 paired.md 中变体减基线的方向相反。",
        "",
        "|对照组|范围|仅结构化答对|仅对照答对|都对|都错|差值（百分点）|按表重抽样中间 95%（百分点）|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for j in (1, 2):
        for label, subset in subsets:
            if not subset:
                continue
            win, loss, both, neither = paired(data[0], data[j], subset)
            low, high = sensitivity(data[0], data[j], subset, q)
            lines.append(
                f"|{NAMES[j]}|{label}|{win}|{loss}|{both}|{neither}|"
                f"{100 * (win - loss) / len(subset):+.2f}|{low:+.2f} 至 {high:+.2f}|"
            )
    lines += [
        "",
        "每个范围按表有放回抽取与原表数相同的表，保留整表全部题目和双方答案。按抽到的题数重算整题正确率之差。固定随机种子 20261213，重复 10,000 次，取排序后第 250、9,750 项。该范围反映对表组成的敏感性，无法反映模型多次生成的波动，也不用于推断官方隐藏集成绩。",
        "",
        "调试阶段与留出阶段的模型、镜像及关键代码版本相同。单次生成还改变了交互协议，因此主比较衡量的是整套工作流差异。错误详情的作用另见[同代码报错对照](feedback.md)。",
        "",
    ]
    return "\n".join(lines)
