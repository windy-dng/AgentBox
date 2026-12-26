"""Compare answers with Python output, independent of prompts and benchmark labels."""

import hashlib
import json
from typing import Any

from .answer import MARKER, validated_answer

MAX_EVIDENCE_BYTES = 64 * 1024


def _digest(data: dict[str, Any]) -> str:
    # Canonical JSON distinguishes "001" from "1" and ignores field order.
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def replay_digest(result: dict[str, Any]) -> str:
    """Fingerprint visible execution results, excluding volatile timing, paths and IDs."""
    error = result.get("error") or {}
    if not isinstance(error, dict):
        error = {"evalue": str(error)}
    return _digest(
        {
            "status": result["status"],
            "stdout": result.get("stdout") or "",
            "result": result.get("result"),
            "truncated": bool(result.get("truncated")),
            "ename": error.get("ename"),
            "evalue": error.get("evalue"),
        }
    )


def field_digest(fields: dict[str, str]) -> str:
    return _digest(fields)


def has_field_contract(fmt: str) -> bool:
    names = MARKER.findall(fmt)
    return bool(names) and len(set(names)) == len(names)


def capture(result: dict[str, Any], fmt: str, review_issue: str | None = None) -> dict[str, str]:
    """Only raw, bounded, fully parseable stdout from a single cell can support an answer."""
    if result["status"] != "ok" or result.get("error"):
        return {"evidence_reason": "execution_failed"}
    if result.get("truncated"):
        return {"evidence_reason": "truncated"}
    if review_issue:
        return {"evidence_reason": "review_issue"}
    if not has_field_contract(fmt):
        return {"evidence_reason": "no_field_contract"}
    stdout = result.get("stdout")
    if not isinstance(stdout, str) or not stdout.strip():
        return {"evidence_reason": "missing_stdout"}
    if len(stdout.encode("utf-8")) > MAX_EVIDENCE_BYTES:
        return {"evidence_reason": "oversize_stdout"}
    try:
        fields = validated_answer(stdout, fmt)
    except ValueError:
        return {"evidence_reason": "incomplete_fields"}
    return {"stdout_fields_sha256": field_digest(fields)}


def compare(trace: list[dict], fields: dict[str, str]) -> tuple[str, int | None]:
    """An intervening failed or partial cell invalidates older evidence. Never use a preview."""
    last = next((turn for turn in reversed(trace) if "observation" in turn), None)
    if not last or last.get("status") != "ok" or last.get("truncated") or last.get("restarted"):
        return "evidence_missing", None
    expected = last.get("stdout_fields_sha256")
    if not expected or last.get("review_issue"):
        return "evidence_missing", None
    if field_digest(fields) != expected:
        return "evidence_mismatch", last["step"]
    return "execution_matched", last["step"]
