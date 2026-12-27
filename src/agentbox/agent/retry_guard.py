"""Conservative checks for repeat arithmetic on in-memory table columns.

Only inspect a bounded Python AST. A failed cell might have stopped before
the relevant line, so request a safe re-read rather than editing the code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import NamedTuple


class Update(NamedTuple):
    frame: str
    key: str
    op: str
    factor: str


class Risk(NamedTuple):
    update: Update
    step: int
    line: int


@dataclass
class Review:
    flags: list[dict]
    after_success: list[Risk]
    after_failure: list[Risk]
    aliases: dict[str, tuple[str, str]]


def _literal(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _helper(node: ast.expr) -> tuple[str, str] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "column_keys"
        and not node.keywords
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Name)
        and (key := _literal(node.args[1])) is not None
    ):
        return node.args[0].id, key.strip()
    return None


def _column(node: ast.expr, aliases: dict[str, tuple[str, str]]) -> tuple[str, str] | None:
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    name = node.value.id
    key = _literal(node.slice)
    if key is not None:
        return name, key
    alias = aliases.get(node.slice.id) if isinstance(node.slice, ast.Name) else _helper(node.slice)
    return alias if alias and alias[0] == name else None


def _update(node: ast.stmt, aliases: dict[str, tuple[str, str]]) -> Update | None:
    if isinstance(node, ast.AugAssign):
        target, op, value = _column(node.target, aliases), node.op, node.value
    elif (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.value, ast.BinOp)
    ):
        target = _column(node.targets[0], aliases)
        op, value, left = node.value.op, node.value.right, node.value.left
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Attribute)
            and left.func.attr == "astype"
        ):
            left = left.func.value
        if _column(left, aliases) != target:
            return None
    else:
        return None
    if not target or not isinstance(op, (ast.Div, ast.FloorDiv, ast.Mult, ast.Sub, ast.Add)):
        return None
    factors = [value]
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Pow):
        factors = [value.left, value.right]
    if not all(isinstance(v, ast.Constant) and type(v.value) in (float, int) for v in factors):
        return None
    # Normalize common unit scales only. Never evaluate an arbitrary expression or power.
    if any(type(v.value) is int and v.value.bit_length() > 256 for v in factors):
        return None
    operand = ast.dump(value)
    if len(factors) == 2:
        base, exponent = (v.value for v in factors)
        if type(base) is int and base in (2, 10) and type(exponent) is int and 0 <= exponent <= 32:
            operand = ast.dump(ast.Constant(base**exponent))
    return Update(*target, type(op).__name__, operand)


def _rebound(name: str, expr: ast.expr) -> bool:
    # A self-copy or cast still contains the previous mutation.
    return not any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(expr))


def inspect_retry(
    code: str,
    step: int,
    watch: list[Risk],
    known_aliases: dict[str, tuple[str, str]] | None = None,
) -> Review:
    """The proposed cell is still unexecuted. Commit the matching branch only after execution."""
    aliases = dict(known_aliases or {})
    if not isinstance(code, str) or len(code.encode("utf8", "replace")) > 65536:
        return Review([], watch, watch, aliases)
    try:
        lines = ast.parse(code).body
    except (SyntaxError, RecursionError, ValueError, UnicodeError):
        return Review([], watch, watch, aliases)
    outstanding = {r.update: r for r in watch}
    # On failure a replacement might not have run. Keep earlier risks as well.
    failed = outstanding.copy()
    frames: set[str] = set()
    columns: set[tuple[str, str]] = set()
    flags = []
    for node in lines:
        edit = _update(node, aliases)
        if edit:
            prior = outstanding.get(edit)
            if prior and edit.frame not in frames and edit[:2] not in columns and len(flags) < 8:
                flags.append(
                    {
                        "failed_step": prior.step,
                        "retry_step": step,
                        "failed_line": prior.line,
                        "retry_line": node.lineno,
                        "operation": edit.op,
                    }
                )
            failed[edit] = Risk(edit, step, node.lineno)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    aliases.pop(t.id, None)
                    key = _helper(node.value)
                    if key:
                        aliases[t.id] = key
                    if _rebound(t.id, node.value):
                        frames.add(t.id)
                elif (col := _column(t, aliases)) and _rebound(col[0], node.value):
                    columns.add(col)
    retained = [r for r in watch if r.update.frame not in frames and r.update[:2] not in columns]
    return Review(flags, retained, list(failed.values()), aliases)


def repeated_updates(trace: list[dict]) -> list[dict]:
    """Review actual consecutive executions only, preserving historical offline semantics."""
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
        previous = inspect_retry(old.get("code", ""), old["step"], [])
        if previous.after_failure:
            warnings.extend(
                inspect_retry(
                    retry.get("code", ""), retry["step"], previous.after_failure, previous.aliases
                ).flags
            )
    return warnings
