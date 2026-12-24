"""Small, label-free diagnostics for closed-form Python observations."""

import ast
import re

from .answer import validated_answer

ANALYSIS_GUIDE = (
    "读取分类值时先核对原表的实际取值和筛选后的行数，留意大小写、空格、连字符和编码。"
    "按题意处理缺失值、计量单位、字符范围与舍入。"
    "统计检验须分别取得统计量和显著性概率，使用 scipy.stats 相应检验函数的返回值。"
    "若结果缺失或非有限，检查样本和计算过程，不能猜值。"
)


def issue(code: str, stdout: str) -> str | None:
    if re.search(r"@[^\s\[\]]+\[\s*[-+]?(nan|inf(?:inity)?)\s*\]", stdout, re.I):
        return "nonfinite"
    if ".corr" not in code:
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "corr"
            and any(
                isinstance(t, ast.Name) and t.id.lower().replace("_", "") in {"pvalue", "pval"}
                for t in node.targets
            )
        ):
            return "coefficient_as_probability"
    return None


def guidance(problem: str | None, stdout: str, fmt: str, *, variables: dict | None = None) -> str:
    if problem == "nonfinite" and any(
        isinstance(v, dict)
        and v.get("type") == "DataFrame"
        and isinstance(v.get("shape"), list)
        and v["shape"][:1] == [0]
        for v in (variables or {}).values()
    ):
        return (
            "变量检查发现零行 DataFrame。下一步只做诊断。请在筛选之前的原始表上"
            "用 value_counts().head(20) 打印筛选列的真实值和频数，核对不同列的语义和拼写，"
            "不要在空表上继续计算。等下一轮拿到类别后再修改筛选并重算。"
        )
    if problem == "nonfinite":
        return (
            "执行返回非有限值。请重新写一个代码块，检查原表的取值和筛选后的行数，"
            "核实输入列与样本是否为空、是否缺失或方差为零，然后重算。"
        )
    if problem == "coefficient_as_probability":
        return (
            "代码把 .corr() 的相关系数用作 p 值。请重写一个代码块，使用适合题意的 "
            "scipy.stats 检验，从同一次检验获取统计量和 p 值，并重新打印所有要求字段。"
        )
    try:
        validated_answer(stdout, fmt)
    except ValueError:
        return ""
    return (
        "执行输出已包含请求的字段。核对依据，满足要求时仅回复 FINAL ANSWER: "
        "和原样的 @字段[值]，不要附带解释或代码。若有计算错误则只提交新的 Python 代码块。"
    )
