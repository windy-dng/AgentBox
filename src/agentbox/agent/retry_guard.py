"""Conservative checks for repeat arithmetic on in-memory table columns.

Only inspect a bounded Python AST. A failed cell might have stopped before
the relevant line, so request a safe re-read rather than editing the code.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import NamedTuple


class _Column(NamedTuple):
    frame: str
    key: str
    via_helper: bool

    def matches(self, other: _Column) -> bool:
        if self.frame != other.frame:
            return False
        if self.via_helper or other.via_helper:
            return self.key.strip() == other.key.strip()
        return self.key == other.key


class Update(NamedTuple):
    frame: str
    key: str
    op: str
    factor: str
    via_helper: bool = False

    def resolved(self) -> Update:
        """Comparison key for a lookup, never for two different literal labels."""
        return self._replace(key=self.key.strip(), via_helper=True)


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


def _lookup(node: ast.expr) -> tuple[str, ast.expr] | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "column_keys"
        and not node.keywords
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Name)
    ):
        return node.args[0].id, node.args[1]
    return None


def _helper(node: ast.expr) -> tuple[str, str] | None:
    call = _lookup(node)
    if call and (key := _literal(call[1])) is not None and key.strip():
        return call[0], key.strip()
    return None


def _unpack(
    target: ast.Tuple | ast.List, value: ast.expr, aliases: dict[str, tuple[str, str]]
) -> None:
    """Remember by, value = column_keys(df, ['region', 'amount']) across model turns."""
    for item in target.elts:
        if isinstance(item, ast.Name):
            aliases.pop(item.id, None)
    call = _lookup(value)
    if not call or not isinstance(call[1], (ast.List, ast.Tuple)):
        return
    names = [item.id for item in target.elts if isinstance(item, ast.Name)]
    keys = [(_literal(item) or "").strip() for item in call[1].elts]
    if (
        len(names) == len(target.elts) == len(keys)
        and len(set(names)) == len(names)
        and all(keys)
        and len(set(keys)) == len(keys)
    ):
        aliases.update((name, (call[0], key)) for name, key in zip(names, keys, strict=True))


def _column(node: ast.expr, aliases: dict[str, tuple[str, str]]) -> _Column | None:
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    name = node.value.id
    key = _literal(node.slice)
    if key is not None:
        return _Column(name, key, False)
    alias = aliases.get(node.slice.id) if isinstance(node.slice, ast.Name) else _helper(node.slice)
    return _Column(*alias, True) if alias and alias[0] == name else None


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
        source = _column(left, aliases)
        if not source or not target or not source.matches(target):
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
    return Update(target.frame, target.key, type(op).__name__, operand, target.via_helper)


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
    # A helper request can resolve to a whitespace-padded original label, in either
    # turn. Two literal references stay distinct, even when their stripped keys match.
    resolved = {r.update.resolved(): r for r in watch}
    # On failure a replacement might not have run. Keep earlier risks as well.
    failed = outstanding.copy()
    frames: set[str] = set()
    columns: set[tuple[str, str]] = set()
    lookup_resets: set[tuple[str, str]] = set()
    all_resets: set[tuple[str, str]] = set()

    def replaced(edit: Update) -> bool:
        if edit.frame in frames or edit[:2] in columns:
            return True
        resets = all_resets if edit.via_helper else lookup_resets
        return (edit.frame, edit.key.strip()) in resets

    flags = []
    for node in lines:
        edit = _update(node, aliases)
        if edit:
            prior = outstanding.get(edit) or (
                resolved.get(edit) if edit.via_helper else outstanding.get(edit.resolved())
            )
            if prior and not replaced(prior.update) and len(flags) < 8:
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
                elif isinstance(t, (ast.Tuple, ast.List)):
                    _unpack(t, node.value, aliases)
                elif (col := _column(t, aliases)) and _rebound(col.frame, node.value):
                    columns.add(col[:2])
                    all_resets.add((col.frame, col.key.strip()))
                    if col.via_helper:
                        lookup_resets.add(col[:2])
    retained = [r for r in watch if not replaced(r.update)]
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
