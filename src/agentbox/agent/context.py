"""Lossy model-facing observations, independent of the authoritative execution record."""

import hashlib
import json
from enum import StrEnum
from typing import Any


class ContextStrategy(StrEnum):
    FULL = "full"
    TRUNCATE = "truncate"
    STRUCTURED = "structured"


def truncate(text: str, head: int, tail: int) -> str:
    if min(head, tail) < 0:
        raise ValueError("Negative truncation limit")
    removed = len(text) - head - tail
    if removed <= 0:
        return text
    return text[:head] + f"[... {removed} chars omitted ...]" + (text[-tail:] if tail else "")


def _text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)


def fingerprint(code: str) -> str:
    code = "\n".join(row.rstrip() for row in code.strip().splitlines() if row.strip())
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def variables_delta(previous: dict, current: dict) -> dict:
    delta = {k: v for k, v in current.items() if previous.get(k) != v or k not in previous}
    for key in previous.keys() - current.keys():
        delta[key] = {"deleted": True}
    return delta


def observation(
    result: dict,
    strategy: ContextStrategy,
    *,
    feedback: bool,
    head: int,
    tail: int,
    delta: dict | None = None,
) -> str:
    ok = result["status"] == "ok"
    if not ok and not feedback:
        return "执行失败"
    pieces = [f"status={result['status']}"]
    for key in ("stdout", "stderr", "result"):
        if result.get(key) is not None and result[key] != "":
            pieces.append(f"{key}: {result[key]}")
    if result.get("truncated"):
        pieces.append("[output capped by runtime]")
    err = result.get("error")
    if err and isinstance(err, dict) and strategy == ContextStrategy.STRUCTURED:
        frames = [
            line
            for line in err.get("traceback", [])
            if "Cell In[" in line
            or "<ipython-input" in line
            or "<module>" in line
            or "ipykernel_" in line
        ]
        err = {"ename": err.get("ename"), "evalue": err.get("evalue"), "traceback": frames[-2:]}
    if err:
        pieces.append(_text(err))
    if strategy == ContextStrategy.STRUCTURED and delta:
        pieces.append("variables: " + _text(delta))
    for out in result.get("outputs") or []:
        path = out.get("path", "").removeprefix("/workspace/")
        pieces.append(f"[image saved: {path}]")
    full = "\n".join(pieces)
    return full if strategy == ContextStrategy.FULL else truncate(full, head, tail)
