"""Secondary review of the nine completed-but-unmatched baseline answers, tune only.

No inference or execution of model text. Recompute selected diagnostics from the
original public tables, without modifying either labels or primary scores.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentbox.eval.dabench import load  # noqa: E402
from agentbox.eval.evidence import verify_run  # noqa: E402
from agentbox.eval.splits import freeze  # noqa: E402

BATCH = "20261223T112445.405076Z"
RUN = "20261223T112445.499714Z"
IDS = {180, 252, 514, 589, 451, 133, 510, 572, 355}


def report() -> str:
    root = ROOT / "data/dabench"
    dest = ROOT / "results/eval" / RUN
    questions, labels, audit = load(root)
    if (
        audit["manifest_sha256"]
        != "c1c6fe38e2c97ee7440d18108d1c9a1d35ad927d6a79bb4f4523691ad8667e87"
    ):
        raise ValueError("Different public dataset")
    split = freeze(root, list(questions), audit["manifest_sha256"])
    result = verify_run(dest, split, questions, labels, root)
    if result["config"]["ids"] != split["tune"] or result["config"]["split"] != "tune":
        raise ValueError("This audit is for the v1.2 baseline full tune group")
    with (dest / "per_question.jsonl").open(encoding="utf8") as fh:
        rows = {
            row["id"]: row
            for row in map(json.loads, fh)
            if row["status"] == "succeeded" and not row["correct"]
        }
    if set(rows) != IDS:
        raise ValueError("Unexpected sample")

    def read(i: int) -> pd.DataFrame:
        return pd.read_csv(root / "da-dev-tables" / questions[i]["file_name"])

    travel = read(180)
    grouped = travel.groupby("Pclass")["Fare"]
    counts = grouped.apply(lambda s: int((((s - s.mean()) / s.std(ddof=0)).abs() > 3).sum()))
    kept = travel.dropna(subset=["Cabin"])
    asia = read(252)
    n = asia.groupby(asia.columns[0])["gdpPercap_1992"].count()
    hotels = read(514)
    cities = hotels.groupby("city_name")["review_count"].mean()
    mean = hotels["review_count"].mean()
    valid = hotels.dropna(subset=["star_rating", "brand_name"])
    eligible = valid[valid["review_count"] >= 100].groupby("brand_name").star_rating.mean()
    sizes = hotels.groupby("brand_name").size()
    best = eligible[sizes.reindex(eligible.index) >= 10].idxmax()
    calls = read(589)
    calls.columns = calls.columns.str.strip()
    dt = pd.to_datetime(calls.timestamp, format="%b %d %Y %I:%M:%S %p")
    subset = calls.loc[dt == pd.Timestamp("2017-04-13 08:00:00")]
    abandoned = int(subset["num. calls abandoned"].sum())
    answered = int(subset["num. calls answered"].sum())
    weather = read(451)

    def compact(s: str) -> str:
        return "".join(s.split())

    predicted = rows[451]["answers"]["missing_values_per_column"]
    missing = weather.isna().sum()
    missing.index = missing.index.str.strip()
    by_column = str(missing.to_dict())
    corrected = predicted.replace("' ", "'")
    if compact(by_column) != compact(corrected) or compact(by_column) != compact(
        dict(labels[451])["missing_values_per_column"]
    ):
        raise ValueError("Recheck whitespace diagnosis")
    series = read(572).sort_values("Date").reset_index(drop=True)
    i = int(series[".SPX"].idxmax())
    if i == 0:
        raise ValueError("Missing prior entry")
    change = (series.loc[i, "AAPL.O"] / series.loc[i - 1, "AAPL.O"] - 1) * 100
    data = read(355)[["Age", "Pclass", "Fare"]].dropna()
    x = np.column_stack([np.ones(len(data)), data.Age, data.Pclass])
    y = data.Fare.to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    df = len(y) - x.shape[1]
    residual = y - x @ beta
    se = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * np.dot(residual, residual) / df)
    p = 2 * student.sf(np.abs(beta / se), df)
    findings = {
        180: (
            "分组统计",
            f"代码先对整列标准化再分组。按舱位分别计算 Z 分数，绝对值超过 3 的人数依次为 {counts[1]}、{counts[2]}、{counts[3]}。",
        ),
        514: (
            "分母与权重",
            f"全部酒店的平均评论数为 {mean:.2f}，对城市均值再平均得到 {cities.mean():.2f}。按全体酒店均值的两倍和一半划界，分别为 {int((cities > mean * 2).sum())} 城和 {int((cities < mean / 2).sum())} 城。下界为一种题意解释。",
        ),
        589: (
            "多轮修复改变口径",
            f"实际接听 {answered} 次、放弃 {abandoned} 次。按放弃数除以接听和放弃之和得到 {100 * abandoned / (answered + abandoned):.2f}%。代码修复列名和标量格式后，仍沿用上一轮错误分母，给出 100%。",
        ),
        510: (
            "遗漏资格条件",
            f"模型选中的品牌在全表仅有 {int(sizes['Firmdale'])} 家酒店。执行至少 10 家酒店和评论数门槛后，最高均值来自 {best}。",
        ),
        355: (
            "回归与显著性",
            f"模型自行划分训练集，还把系数绝对值当成显著性依据。用全部 {len(y)} 个有效样本拟合带截距 OLS，两个系数为 {beta[1]:.2f}、{beta[2]:.2f}，双侧 t 检验 p 值为 {p[1]:.4g}、{p[2]:.4g}。",
        ),
        451: (
            "字段规范",
            f"逐列复算后 {len(missing)} 个缺失值计数均匹配。模型保留源列名首部空格，导致字典文本与参考值不同。",
        ),
        133: (
            "样本范围歧义",
            f"全体年龄中位数为 {travel.Age.median():g}，删除缺少舱号的行后剩 {len(kept)} 行，年龄中位数为 {kept.Age.median():g}。题面提及全部乘客，参考值使用后者。",
        ),
        252: (
            "缺少统计依据",
            f"每个国家该年度最多 {int(n.max())} 个观测值，无法据此按国家估计偏度。代码计算全列后直接打印固定国家名，缺乏依据，标签也需要人工核查。",
        ),
        572: (
            "日期粒度",
            f"题面要求年月，标签给到日。模型计算前就缩减了日期精度，导致前一天判断错误。使用完整日期定位并对照上一条记录，变化为 {change:.2f}%。",
        ),
    }
    lines = [
        "# 结构化 CodeAct 基线错例复核",
        "",
        f"调试集 {result['n']} 题中，{len(rows)} 题返回了格式合格的答案，但没有匹配全部公开标签。这里只复核这部分，另有 {result['failed']} 题未正常提交答案。以下是分析者依据原始记录编写的固定统计检查，不运行模型代码，不改主分数。",
        "",
        "|题号与轨迹|问题|独立检查|",
        "|---|---|---|",
    ]
    for key, (kind, detail) in findings.items():
        link = f"../../eval/{RUN}/trace_{key}.json"
        lines.append(f"|[{key}]({link})|{kind}|{detail}|")
    lines += [
        "",
        "## 对下一轮开发的启示",
        "",
        "1. 代码重试时保留原始分母、筛选和分组条件，特别是重用前一轮变量时。用第 589 题验证能否发现口径被更换。",
        "2. 对有多个过滤条件的题，输出每步样本量。对逐组统计，记录每组样本量与标准化范围。",
        "3. 把格式差异、题意歧义和实际计算错误分开记录。修正输入规范或评分规则前保留原始答卷和标签，另开实验。",
        "",
        f"固定复核脚本的 SHA-256 为 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    text = report()
    out = ROOT / "results/experiments" / BATCH / "baseline-review.md"
    out.write_text(text, encoding="utf8")
    print(text)
