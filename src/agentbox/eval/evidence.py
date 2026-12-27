"""Read back an evaluation from its frozen inputs, traces and answers.

These checks catch incomplete runs and accidental mixing of evidence. They do
not attest that a model was used or that its analysis is mathematically sound.
"""

import hashlib
import json
import math
from pathlib import Path

from agentbox.agent.answer import validated_answer
from agentbox.agent.execution_evidence import compare

from .scorer import score, summary


def digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def input_hash(task: dict, content: bytes) -> str:
    return digest({"question": task, "file_sha256": hashlib.sha256(content).hexdigest()})


def read_metadata(folder: Path, split: dict) -> dict:
    meta = json.loads((folder / "frozen.json").read_text("utf8"))
    cfg = meta["config"]
    ids = cfg["ids"]
    name = cfg["split"]
    if (
        folder.is_symlink()
        or meta["run_id"] != folder.name
        or meta.get("official_test") is not False
        or name not in ("test", "tune")
        or not ids
        or ids != split[name][: len(ids)]
        or cfg["seed"] != split["seed"]
        or cfg["manifest"] != split["manifest_sha256"]
        or meta["configuration_sha256"] != digest(cfg)
        or meta["full_holdout"] != (name == "test" and ids == split["test"])
    ):
        raise ValueError("Invalid frozen configuration, split or run directory")
    return meta


def _check_execution_evidence(row: dict, trace: dict, task: dict, strict: bool) -> None:
    """Cross-check v1.3 answer claims without requiring full stdout in the public trace."""
    events, steps = trace["events"], trace["steps"]
    corrections = [e["data"] for e in events if e["type"] == "evidence_correction"]
    if len(corrections) > 1 or row.get("evidence_corrections") != len(corrections):
        raise ValueError("Inconsistent evidence correction count")
    for event in corrections:
        number = event["step"]
        if not (1 <= number <= len(steps)) or steps[number - 1]["status"] != event["reason"]:
            raise ValueError("Mismatched evidence correction")
    if row["status"] != "succeeded":
        if (
            row.get("verification") != "unverified"
            or row.get("evidence_step") is not None
            or row.get("answer")
            or row.get("answers")
        ):
            raise ValueError("Evidence claimed on failed task")
        return
    fields = validated_answer(row["answer"], task["format"])
    if row.get("answers") != fields:
        raise ValueError("Parsed fields differ from answer")
    terminal = events[-1]["data"]
    verdict, number = compare(steps, fields)
    if verdict == "evidence_missing" and not strict and not corrections:
        verdict = "format_checked_only" if fields else "unverified"
    if verdict not in ("execution_matched", "format_checked_only", "unverified"):
        raise ValueError("Answer did not match execution evidence")
    if any(
        d.get("verification") != verdict or d.get("evidence_step") != number
        for d in (row, terminal)
    ):
        raise ValueError("Contradictory evidence claim")
    if number is not None:
        recorded = [e["data"] for e in events if e["type"] == "observation"]
        if (
            not recorded
            or number < 1
            or number > len(steps)
            or recorded[-1]["step"] != number
            or recorded[-1].get("stdout_fields_sha256")
            != steps[number - 1].get("stdout_fields_sha256")
            or recorded[-1].get("status") != "ok"
            or recorded[-1].get("truncated")
            or recorded[-1].get("restarted")
            or recorded[-1].get("review_issue")
        ):
            raise ValueError("Execution evidence missing from observation")


def _check_retry_evidence(row: dict, trace: dict) -> None:
    """A prevented proposal consumes a turn, but cannot have run or supplied evidence."""
    steps = trace["steps"]
    events = trace["events"]
    previews = [e["data"] for e in events if e["type"] == "preview"]
    ready = bool(
        previews and previews[0].get("status") == "ok" and not previews[0].get("restarted")
    )
    if (
        row.get("retry_guard") is not True
        or row.get("column_helper_ready") is not ready
        or len(previews) != 1
        or previews[0].get("column_helper_ready") is not ready
    ):
        raise ValueError("Inconsistent guard or column preview metadata")
    blocked = [s for s in steps if s.get("status") == "retry_blocked"]
    logs = [e["data"] for e in events if e["type"] == "retry_blocked"]
    if len(blocked) != len(logs) or row.get("retry_block_count") != len(blocked):
        raise ValueError("Inconsistent retry block count")
    executed = {e["data"]["step"] for e in events if e["type"] in {"observation", "code"}}
    for turn, event in zip(blocked, logs, strict=True):
        number = turn["step"]
        if (
            not turn.get("retry_flags")
            or event != {"step": number, "flags": turn["retry_flags"]}
            or number in executed
            or "observation" in turn
            or not 1 <= number <= len(steps)
            or steps[number - 1] != turn
            or any(
                not 1 <= f["failed_step"] < number
                or steps[f["failed_step"] - 1]["status"] not in {"error", "timeout"}
                or f["retry_step"] != number
                for f in turn["retry_flags"]
            )
        ):
            raise ValueError("Inconsistent blocked proposal")
    if blocked and row["status"] == "succeeded":
        last = blocked[-1]["step"]
        if not any(s.get("status") == "ok" for s in steps[last:]) or (
            row.get("answers") and (row.get("evidence_step") or 0) <= last
        ):
            raise ValueError("No successful execution after blocked proposal")


def verified_rows(
    folder: Path,
    meta: dict,
    questions: dict,
    labels: dict,
    root: Path,
    *,
    partial: bool = False,
    recover: bool = False,
) -> list[dict]:
    cfg = meta["config"]
    file = folder / "per_question.jsonl"
    if file.is_symlink():
        raise ValueError("Unexpected results symlink")
    rows = []
    if file.exists():
        with file.open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
    if recover and partial and len(rows) < len(cfg["ids"]):
        expected = cfg["ids"][len(rows)]
        orphan = folder / f"trace_{expected}.json"
        if orphan.is_symlink():
            raise ValueError("Invalid trace path")
        if orphan.exists():
            content = orphan.read_bytes()
            snapshot = json.loads(content).get("question_result")
            if not isinstance(snapshot, dict) or "trace_sha256" in snapshot:
                raise ValueError("Missing recovery record. Inspect interrupted run.")
            rows.append({**snapshot, "trace_sha256": hashlib.sha256(content).hexdigest()})
    ids = [r["id"] for r in rows]
    if ids != cfg["ids"][: len(rows)] or (not partial and ids != cfg["ids"]):
        raise ValueError("Missing, duplicate or out-of-order results")
    cache = {}
    for row in rows:
        i = row["id"]
        name = f"trace_{i}.json"
        path = folder / name
        if row["trace_path"] != name or path.is_symlink():
            raise ValueError(f"Invalid trace for question {i}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"Trace changed for question {i}")
        trace = json.loads(raw)
        if "question_result" in trace and trace["question_result"] != {
            k: v for k, v in row.items() if k != "trace_sha256"
        }:
            raise ValueError("Recovered result and JSONL disagree")
        task = questions[i]
        filename = task["file_name"]
        if filename not in cache:
            cache[filename] = (root / "da-dev-tables" / filename).read_bytes()
        if (
            trace["id"] != i
            or trace["run_id"] != folder.name
            or trace["input_sha256"] != input_hash(task, cache[filename])
            or trace["configuration_sha256"] != meta["configuration_sha256"]
            or row["model"] != cfg["llm_model"]
            or row["model"] == "scripted"
            or row.get("scripted")
            or row["prompt_version"] != cfg["prompt_version"]
            or row["status"] not in ("succeeded", "failed")
            or not math.isfinite(row["elapsed"])
            or row["elapsed"] < 0
            or row["steps"] != len(trace["steps"])
            or not trace["events"]
        ):
            raise ValueError(f"Evidence mismatch for question {i}")
        terminal = trace["events"][-1]
        passed = row["status"] == "succeeded"
        kind = "answer" if passed else "error"
        if terminal["type"] != kind or row[kind] != terminal["data"][kind]:
            raise ValueError(f"Final event mismatch for question {i}")
        if "require_evidence" in cfg and cfg.get("protocol") != "single_pass":
            _check_execution_evidence(row, trace, task, cfg["require_evidence"])
        if (
            cfg.get("retry_guard_policy") == "check_on_retry"
            and cfg.get("protocol") != "single_pass"
        ):
            _check_retry_evidence(row, trace)
        checks = score(row["answer"] if passed else "", labels[i])
        if any(row.get(k) != v for k, v in checks.items()):
            raise ValueError(f"Score mismatch for question {i}")
        steps = trace["steps"]
        results = [e["data"] for e in trace["events"] if e["type"] in ("preview", "observation")]
        errors = ("error", "timeout", "kernel_died", "interrupted")
        used = {
            k: sum(s["usage"].get(k, 0) for s in steps)
            for k in ("prompt_tokens", "completion_tokens")
        }
        complete = all(all(k in s["usage"] and s["usage"][k] >= 0 for k in used) for s in steps)
        counters = dict(
            usage=used,
            usage_complete=complete,
            execution_errors=sum(e["status"] in errors for e in results),
            timeouts=sum(e["status"] == "timeout" for e in results),
            kernel_restarts=sum(bool(s.get("restarted")) for s in steps),
            format_corrections=sum(e["type"] == "format_correction" for e in trace["events"]),
        )
        if any(row[k] != v for k, v in counters.items()):
            raise ValueError(f"Trace counters disagree for question {i}")
    return rows


def verify_run(folder: Path, split: dict, questions: dict, labels: dict, root: Path) -> dict:
    meta = read_metadata(folder, split)
    rows = verified_rows(folder, meta, questions, labels, root)
    expected = {**meta, **summary(rows)}
    actual = json.loads((folder / "summary.json").read_text("utf8"))
    if actual != expected:
        raise ValueError(f"Summary does not match evidence in {folder.name}")
    return expected
