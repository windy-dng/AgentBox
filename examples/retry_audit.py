"""Flag a narrow class of possibly repeated updates across CodeAct retries.

Offline review only. A failed cell may stop before a statement or commit changes
before raising. An AST alone cannot distinguish those cases. Never run a cell.
"""

from __future__ import annotations

import ast
from typing import NamedTuple


class Update(NamedTuple):
    name: str
    key: str
    op: str
    expression: str


def _column(node: ast.expr) -> tuple[str, str] | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.value.id, node.slice.value
    return None


def _update(node: ast.stmt) -> Update | None:
    if isinstance(node, ast.AugAssign):
        target, op, value = _column(node.target), node.op, node.value
        expr = node
    elif (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.value, ast.BinOp)
    ):
        target = _column(node.targets[0])
        op, value, left = node.value.op, node.value.right, node.value.left
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Attribute)
            and left.func.attr == "astype"
        ):
            left = left.func.value
        if _column(left) != target:
            return None
        expr = node.value
    else:
        return None
    if not target or not isinstance(op, (ast.Div, ast.FloorDiv, ast.Mult, ast.Sub, ast.Add)):
        return None
    # Accept numeric literals and e.g. 10**9. Do not compute powers or evaluate input.
    factors = [value]
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Pow):
        factors = [value.left, value.right]
    if not all(isinstance(v, ast.Constant) and type(v.value) in (float, int) for v in factors):
        return None
    return Update(*target, type(op).__name__, ast.dump(expr))


def _updates(code: str, *, retry: bool) -> dict[Update, int]:
    if not isinstance(code, str) or len(code.encode("utf8", "replace")) > 65536:
        return {}
    try:
        lines = ast.parse(code).body
        updates = {}
        replaced_frames = set()
        replaced_columns = set()
        for node in lines:
            edit = _update(node)
            if (
                edit
                and edit.name not in replaced_frames
                and (edit.name, edit.key) not in replaced_columns
            ):
                updates[edit] = node.lineno
            if retry and isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        replaced_frames.add(t.id)
                    elif not edit and (column := _column(t)):
                        replaced_columns.add(column)
        return updates
    except (SyntaxError, RecursionError, ValueError, UnicodeError):
        return {}


def repeated_updates(trace: list[dict]) -> list[dict]:
    """Inspect consecutive executions in one generation. Return no source text or labels."""
    warnings = []
    for old, retry in zip(trace, trace[1:]):
        if (
            old.get("status") not in {"error", "timeout"}
            or retry.get("status") not in {"error", "timeout", "ok"}
            or type(old.get("generation")) is not int
            or old["generation"] != retry.get("generation")
            or old.get("restarted")
            or retry.get("restarted")
            or type(old.get("step")) is not int
            or retry.get("step") != old["step"] + 1
        ):
            continue
        first = _updates(old.get("code", ""), retry=False)
        if not first:
            continue
        for key, current in _updates(retry.get("code", ""), retry=True).items():
            if key in first:
                warnings.append(
                    {
                        "failed_step": old["step"],
                        "retry_step": retry["step"],
                        "failed_line": first[key],
                        "retry_line": current,
                        "operation": key.op,
                    }
                )
    return warnings
