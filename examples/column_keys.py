"""Opt-in, session-local column lookup for AgentBox. No model code runs on the host."""

from __future__ import annotations

import inspect
from typing import Protocol


def column_keys(frame: object, keys: str | list[str] | tuple[str, ...]) -> str | list[str]:
    """Return original string labels in request order, or fail on uncertainty.

    This definition is also sent verbatim to a new Python kernel. Keep it self-contained.
    """
    columns = getattr(frame, "columns", None)
    if columns is None or isinstance(columns, (str, bytes)):
        raise TypeError("Pass a table with string column names")
    if not isinstance(keys, (str, list, tuple)):
        raise TypeError("Expected one string or a list or tuple of strings")
    single = isinstance(keys, str)
    requested = [keys] if single else keys
    if not requested:
        raise ValueError("Request at least one column")
    labels: dict[str, str] = {}
    collisions: set[str] = set()
    for name in columns:
        if not isinstance(name, str):
            raise TypeError("Only flat string columns are supported")
        key = name.strip()
        if key in labels:
            collisions.add(key)
        else:
            labels[key] = name
    picked: list[str] = []
    used: set[str] = set()
    for index, name in enumerate(requested):
        if not isinstance(name, str):
            raise TypeError("Only string requests are supported")
        key = name.strip()
        if not key:
            raise ValueError(f"Empty request at index {index}")
        if key in collisions:
            raise ValueError(f"Ambiguous column at request index {index}")
        if key not in labels:
            raise KeyError(f"Missing column at request index {index}")
        if key in used:
            raise ValueError(f"Repeated column at request index {index}")
        picked.append(labels[key])
        used.add(key)
    return picked[0] if single else picked


USAGE = (
    "当前 Python 内核已提供 column_keys(df, keys) 函数，不要重新定义。"
    "取列时请用 df[column_keys(df, features)] 和 df[column_keys(df, target)]。"
    "传入字符串返回原始列名，传入列表返回原始列名列表。"
    "它只忽略请求和表头两端的空白。重名、缺失或重复选择会报错，"
    "请核对表头，不能猜测或批量改名。"
)


def definition() -> str:
    """Constant kernel cell, independent of user data, labels and the question."""
    return (
        "if 'column_keys' in globals():\n"
        "    raise RuntimeError('column_keys already exists in this kernel')\n"
        + inspect.getsource(column_keys)
    )


class PythonSession(Protocol):
    async def execute(self, code: str) -> dict: ...


async def prepare(session: PythonSession, payload: dict) -> dict:
    """Install the helper before CodeAct starts in the same fresh, non-resumed kernel."""
    prior = payload.get("constraints")
    if prior is not None and not isinstance(prior, str):
        raise TypeError("Expected text constraints")
    constraints = f"{prior}\n{USAGE}" if prior else USAGE
    if len(constraints) > 16384:
        raise ValueError("Column instructions exceed the job constraint limit")
    outcome = await session.execute(definition())
    if outcome.get("status") != "ok" or outcome.get("restarted"):
        raise RuntimeError("Could not prepare column lookup in this session")
    return {**payload, "constraints": constraints}
