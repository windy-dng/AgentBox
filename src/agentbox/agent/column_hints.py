"""Bounded hints for a scalar pandas KeyError. No code edits or label normalization."""

from __future__ import annotations


def column_hint(error: object, variables: dict) -> tuple[str, str] | None:
    """Look for an exact match after removing edge whitespace, using summaries only.

    Never interpolate untrusted frame names, labels or exceptions into instructions.
    The bridge keeps at most 50 columns and 80 characters of each label.
    Skip truncated or incomplete summaries rather than infer a unique match.
    """
    if not isinstance(error, dict) or error.get("ename") != "KeyError":
        return None
    key = error.get("evalue")
    if not isinstance(key, str) or not key or len(key) > 400:
        return None
    matches = []
    for item in variables.values():
        if not isinstance(item, dict) or item.get("type") != "DataFrame":
            continue
        names = item.get("columns")
        shape = item.get("shape")
        if (
            not isinstance(names, list)
            or not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or len(names) != shape[1]
            or len(names) > 50
            or any(not isinstance(name, str) or len(name) >= 80 for name in names)
        ):
            return None
        for name in names:
            stripped = name.strip()
            # DataFrame.__getitem__ and DataFrameGroupBy.__getitem__ use
            # different scalar KeyError messages for the same missing key.
            if stripped and key in (repr(stripped), repr("Column not found: " + stripped)):
                matches.append(name)
    if not matches or all(name == name.strip() for name in matches):
        return None
    if len(matches) != 1:
        return (
            "ambiguous",
            "多个列名去除两端空白后相同。请用 repr 检查实际表头和所属表，"
            "不要批量去空格或任取第一列。无法确定时请说明歧义。",
        )
    name = matches[0]
    left, right = len(name) - len(name.lstrip()), len(name) - len(name.rstrip())
    return (
        "whitespace",
        f"变量摘要中有一个候选列名，开头有 {left} 个、末尾有 {right} 个空白字符。"
        "请用 repr 查看实际列名，确认所属表和含义。若唯一匹配，请用原始列名取值，"
        "不要批量重命名或复用刚才失败的键。",
    )
