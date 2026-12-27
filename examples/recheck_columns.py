"""Diagnose one previously observed DABench failure. No benchmark scores are updated."""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
QUESTION = 590
MANIFEST = "c1c6fe38e2c97ee7440d18108d1c9a1d35ad927d6a79bb4f4523691ad8667e87"
TABLE = "17da5edda18a5a5c2168f5f06a0a90604efef810cac0d17492723ddad2685753"
TERMINAL = {"succeeded", "failed"}


def literal_columns(code: str) -> tuple[str, ...] | None:
    """Read only simple literal assignments in the first cell. Never evaluate a cell."""
    if len(code.encode()) > 65536:
        return None
    try:
        nodes = ast.parse(code).body
    except (ValueError, SyntaxError, RecursionError):
        return None
    parts = {}
    for node in nodes:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in {"features", "target"}:
            continue
        if target.id in parts:
            return None
        values = [node.value]
        if target.id == "features":
            if not isinstance(node.value, (ast.Tuple, ast.List)):
                return None
            values = node.value.elts
        if not values or not all(
            isinstance(v, ast.Constant) and isinstance(v.value, str) for v in values
        ):
            return None
        parts[target.id] = tuple(v.value for v in values)
    if len(parts) != 2:
        return None
    return parts["features"] + parts["target"]


def count_lookups(headers: list[str], requests: tuple[str, ...]) -> dict:
    """Compare exact, header-only stripping, and unique matching without changing the table."""
    counts = Counter(headers)
    stripped = Counter(h.strip() for h in headers)
    exact = header_only = resolved = ambiguous = missing = 0
    for key in requests:
        exact += counts[key] == 1
        header_only += stripped[key] == 1
        candidates = stripped[key.strip()] if key.strip() else 0
        resolved += candidates == 1
        ambiguous += candidates > 1
        missing += candidates == 0
    return dict(
        requested=len(requests),
        exact=exact,
        strip_headers_only=header_only,
        unique_trimmed=resolved,
        ambiguous=ambiguous,
        missing=missing,
    )


def summarize(enabled: bool, result: dict, error_names: list[str | None], hit: bool) -> dict:
    steps = result["trace"]
    if len(steps) != result["steps"] or not result["usage_complete"]:
        raise ValueError("Incomplete trace or model usage")
    if result["status"] not in TERMINAL or (hit and result["status"] != "succeeded"):
        raise ValueError("Contradictory score and status")
    observations = [s for s in steps if "observation" in s]
    if len(observations) != len(error_names):
        raise ValueError("Missing analysis-cell observations")
    if result["execution_errors"] != sum(
        s["status"] in {"error", "timeout", "kernel_died", "interrupted"} for s in observations
    ):
        raise ValueError("Incorrect execution error count")
    if any(
        name is not None and step["status"] == "ok"
        for step, name in zip(observations, error_names, strict=True)
    ):
        raise ValueError("Exception recorded on a successful cell")
    if any(sum(s["usage"][key] for s in steps) != total for key, total in result["usage"].items()):
        raise ValueError("Model usage does not add up")
    hints = [s["step"] for s in observations if "column_hint" in s]
    if len(hints) != result.get("column_hint_count", 0) or (hints and not enabled):
        raise ValueError("Column hint count differs from the trace")
    return {
        "column_hints": enabled,
        "matched": hit,
        "status": result["status"],
        "error": result["error"],
        "verification": result["verification"],
        "turns": len(steps),
        "tokens": sum(result["usage"].values()),
        "action_status": [s["status"] for s in steps],
        "analysis_exceptions": error_names,
        "hint_steps": hints,
    }


def audit(batch: str) -> dict:
    """Re-score saved traces; reconstruct the diagnostic without running any model code."""
    if not re.fullmatch(r"case-590-[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", batch):
        raise ValueError("Expected a case-590 run directory name")
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    from run_dabench import plan

    from agentbox.eval.runner import source_identity
    from agentbox.eval.scorer import score

    folder = ROOT / "results/evidence" / batch
    if folder.is_symlink() or folder.resolve().parent != (ROOT / "results/evidence").resolve():
        raise ValueError("Expected a local trial directory")
    meta = json.loads((folder / "summary.json").read_text("utf8"))
    previous = json.loads((ROOT / "docs/column-diagnostics.json").read_text("utf8"))
    # Audit old observations against their original published sources, never the new prompt.
    pinned = json.loads((ROOT / "docs/column-case.json").read_text("utf8"))
    spec, (_, questions, labels, data) = plan("evidence")
    raw = (data / "da-dev-tables" / questions[QUESTION]["file_name"]).read_bytes()
    if not (
        meta["complete"] is True
        and meta["selected_after_failure"] is True
        and meta["question_id"] == spec["ids"][41] == QUESTION
        and meta["manifest"] == spec["manifest"] == MANIFEST
        and meta["table_sha256"] == hashlib.sha256(raw).hexdigest() == TABLE
        and meta["configuration"] == spec["groups"][1]
        and meta["source"] == previous["source"] == pinned["source"]
        and meta["source"]["scorer_sha256"] == source_identity()["scorer_sha256"]
        and meta["model"] == previous["model"]
        and meta["image"] == previous["image"]
        and meta["prompt_version"] == pinned["prompt_version"] == "agentbox-codeact-v1.3.1"
    ):
        raise ValueError("Trial is incomplete or a different configuration")
    headers = next(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    first = []
    requests = []
    comparisons = []
    for enabled, signed in zip((False, True), meta["cases"], strict=True):
        path = folder / ("on.json" if enabled else "off.json")
        if path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("Unexpected trace file")
        saved = path.read_bytes()
        if hashlib.sha256(saved).hexdigest() != signed["trace_sha256"]:
            raise ValueError("Trial trace digest differs")
        full = json.loads(saved)
        result = full["result"]
        if result["prompt_version"] != meta["prompt_version"]:
            raise ValueError("Trace version differs from the original trial")
        hit = score(result["answer"] if result["status"] == "succeeded" else "", labels[QUESTION])[
            "correct"
        ]
        item = summarize(enabled, result, full["exceptions"], hit)
        if item != {k: v for k, v in signed.items() if k != "trace_sha256"}:
            raise ValueError("Summary differs from the recorded actions")
        first.append(result["trace"][0].get("code", ""))
        keys = literal_columns(first[-1])
        requests.append(keys)
        comparisons.append(count_lookups(headers, keys) if keys else None)
    return {
        **meta,
        "batch": batch,
        "same_first_code": first[0] == first[1],
        "same_literal_keys": requests[0] is not None and requests[0] == requests[1],
        "lookup_counts": comparisons,
    }


def render(report: dict) -> str:
    """Reproduce the counts without loading the dataset, traces or model."""
    if (
        report["question_id"] != QUESTION
        or report["selected_after_failure"] is not True
        or report["complete"] is not True
        or report["manifest"] != MANIFEST
        or report["table_sha256"] != TABLE
    ):
        raise ValueError("Expected a completed post-hoc diagnostic")
    lines = [
        "# 第 590 号题的列名诊断",
        "",
        "这道题在原调试集内排第 42。两组均从原题开始，采用相同的模型、表格、严格核对和步数上限。"
        "每组使用独立会话，所有动作由模型生成。该题因曾经失败而选入，本次复测不参与原有评分。",
        "",
        "|列名提示|模型轮数|KeyError 次数|提示轮次|token|终态|匹配标签|",
        "|---|---:|---:|---|---:|---|---|",
    ]
    for enabled, case in zip((False, True), report["cases"], strict=True):
        actions = case["action_status"]
        if (
            case["column_hints"] is not enabled
            or case["turns"] != len(actions)
            or case["turns"] > report["configuration"]["max_steps"]
            or case["tokens"] < 0
            or (not enabled and case["hint_steps"])
            or case["status"] not in TERMINAL
            or (case["status"] == "failed" and (case["matched"] or not case["error"]))
        ):
            raise ValueError("Contradictory diagnostic counts")
        events = "、".join(map(str, case["hint_steps"])) or "无"
        errors = case["analysis_exceptions"].count("KeyError")
        lines.append(
            f"|{'开启' if enabled else '关闭'}|{len(actions)}|{errors}|{events}|"
            f"{case['tokens']:,}|`{case['error'] or case['status']}`|{'是' if case['matched'] else '否'}|"
        )
    if report["same_literal_keys"] and len(report["lookup_counts"]) == 2:
        left, right = report["lookup_counts"]
        if (
            not left
            or left != right
            or left["requested"] != (left["unique_trimmed"] + left["ambiguous"] + left["missing"])
        ):
            raise ValueError("Inconsistent header lookup counts")
        lines.extend(
            [
                "",
                f"两组首轮代码{'相同' if report['same_first_code'] else '不同'}，"
                f"请求的特征和目标列名相同，共 {left['requested']} 个。对比这组固定的键与原始 CSV 表头，"
                "只解析字符串字面量，不执行模型代码。",
                "",
                "|静态检查方式|可唯一定位的键|",
                "|---|---:|",
                f"|按原样精确匹配|{left['exact']}|",
                f"|只去除表头两端空白|{left['strip_headers_only']}|",
                f"|同时去除键和表头两端空白，要求唯一|{left['unique_trimmed']}|",
                "",
                f"第三种方式存在歧义 {left['ambiguous']} 个，仍缺失 {left['missing']} 个。"
                "这里只检查列名对应关系，没有改写表格或重新执行回归预测。",
            ]
        )
    lines.extend(
        [
            "",
            "原始运行保存在本地。运行 `python examples/recheck_columns.py --show` 可从"
            "[无题文的摘要](column-case.json)复算表格。[复盘与限制](repair-notes.md)解释了后续动作。",
            "",
        ]
    )
    return "\n".join(lines)


async def experiment() -> None:
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    from local_model import local_model
    from run_dabench import SANDBOX, configuration, plan

    from agentbox.agent.codeact import CodeAct
    from agentbox.agent.prompts import PROMPT_VERSION
    from agentbox.eval.embedded import LocalSession
    from agentbox.eval.runner import source_identity, stamp, write
    from agentbox.eval.scorer import score
    from agentbox.runtime.session_manager import SessionManager

    spec, (_, questions, labels, data) = plan("evidence")
    if spec["manifest"] != MANIFEST or spec["ids"][41] != QUESTION:
        raise ValueError("Expected the original tune split and question order")
    strict = spec["groups"][1]
    if not strict["require_evidence"] or strict["protocol"] != "codeact":
        raise ValueError("Expected strict CodeAct")
    cfg = configuration(SANDBOX, "column_case_" + uuid4().hex, strict)
    if cfg.scripted:
        raise ValueError("This comparison requires normal inference")
    task = questions[QUESTION]
    name = task["file_name"]
    table = (data / "da-dev-tables" / name).read_bytes()
    if hashlib.sha256(table).hexdigest() != TABLE:
        raise ValueError("Different CSV content")
    original = {k: task[k] for k in ("question", "format", "constraints")}
    original.update(files=[name], require_evidence=True)
    previous = json.loads((ROOT / "docs/column-diagnostics.json").read_text("utf8"))
    if previous["source"] != source_identity():
        raise ValueError(
            "For new inference use the current agent. This trial belongs to v1.3.1 (bd2f946)."
        )
    folder = ROOT / "results/evidence" / ("case-590-" + stamp())
    folder.mkdir(parents=True)
    print("Local report", folder.name, flush=True)
    summary = {
        "complete": False,
        "selected_after_failure": True,
        "question_id": QUESTION,
        "manifest": MANIFEST,
        "table_sha256": TABLE,
        "prompt_version": PROMPT_VERSION,
        "source": source_identity(),
        "configuration": strict,
        "cases": [],
    }

    class ObservedSession(LocalSession):
        async def execute(self, code: str, timeout_s: float | None = None) -> dict:
            outcome = await super().execute(code, timeout_s=timeout_s)
            error = outcome.get("error") or {}
            ename = error.get("ename") if isinstance(error, dict) else None
            # Never export exception messages or arbitrary user-defined class names.
            if ename and ename not in {
                "KeyError",
                "TypeError",
                "ValueError",
                "AttributeError",
                "NameError",
                "IndexError",
                "SyntaxError",
                "ImportError",
                "ModuleNotFoundError",
                "DTypePromotionError",
                "NotFittedError",
            }:
                ename = "other"
            exceptions.append(ename)
            return outcome

    manager = SessionManager(cfg)
    try:
        await manager.start()
        summary["image"] = manager.docker.image
        if summary["image"] != previous["image"]:
            raise ValueError("Sandbox image changed")
        async with local_model() as (model, identity):
            if identity != previous["model"]:
                raise ValueError("Model or sampling options changed")
            summary["model"] = identity
            write(folder / "summary.json", summary)
            for enabled in (False, True):
                print("column_hints", enabled, flush=True)
                exceptions: list[str | None] = []

                async def progress(kind: str, event: dict) -> None:
                    if kind == "observation":
                        print(
                            "step",
                            event["step"],
                            event["status"],
                            exceptions[-1],
                            event.get("column_hint", "-"),
                            flush=True,
                        )

                before = model.completed
                async with ObservedSession(manager) as box:
                    await box.create_session()
                    await box.upload("data/" + name, table)
                    result = await CodeAct(cfg, model).run(
                        box, {**original, "column_hints": enabled}, emit=progress
                    )
                # The fixed file preview is outside the model action loop.
                if not exceptions or exceptions[0] or result["steps"] != model.completed - before:
                    raise ValueError("Preview or model count mismatch")
                passed = result["status"] == "succeeded"
                hit = score(result["answer"] if passed else "", labels[QUESTION])["correct"]
                record = summarize(enabled, result, exceptions[1:], hit)
                private = folder / ("on.json" if enabled else "off.json")
                write(private, {"result": result, "exceptions": exceptions[1:]})
                record["trace_sha256"] = hashlib.sha256(private.read_bytes()).hexdigest()
                summary["cases"].append(record)
                write(folder / "summary.json", summary)
                print("recorded", record["turns"], record["status"], "match", hit, flush=True)
            if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
                raise RuntimeError("Residual test sessions")
    finally:
        await manager.shutdown()
    summary["complete"] = True
    write(folder / "summary.json", summary)
    print("Two diagnostic trials complete. Original benchmark unchanged.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run-local", action="store_true")
    options.add_argument("--show", action="store_true", help="Render saved counts offline")
    options.add_argument(
        "--audit-local", metavar="BATCH", help="Verify a local trial without inference"
    )
    args = parser.parse_args()
    if args.run_local:
        os.chdir(ROOT)
        asyncio.run(experiment())
    elif args.show:
        print(render(json.loads((ROOT / "docs/column-case.json").read_text("utf8"))), end="")
    elif args.audit_local:
        os.chdir(ROOT)
        report = audit(args.audit_local)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            json.dumps(
                {
                    "mode": "plan",
                    "question_id": QUESTION,
                    "column_hints": [False, True],
                    "model_calls": 0,
                }
            )
        )


if __name__ == "__main__":
    main()
