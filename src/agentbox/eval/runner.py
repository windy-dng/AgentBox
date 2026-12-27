"""No API call without --run-local. Model and AgentBox endpoint must be loopback."""

import argparse
import asyncio
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from agentbox.agent.codeact import CodeAct
from agentbox.agent.execution_evidence import has_field_contract
from agentbox.agent.llm_client import OpenAICompatClient, validate_endpoint
from agentbox.agent.prompts import PROMPT_VERSION
from agentbox.config import Settings
from agentbox.sdk.client import AsyncAgentBox

from .ablation import matrix
from .dabench import load
from .embedded import Embedded
from .evidence import digest, input_hash, read_metadata, verified_rows
from .scorer import score, summary
from .single_pass import single_pass
from .splits import freeze


def write(path: Path, obj: dict) -> None:
    publish(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def publish(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with tmp.open("x", encoding="utf8") as f:
        f.write(text)
    tmp.replace(path)


def commit_rows(folder: Path, rows: list[dict]) -> None:
    publish(
        folder / "per_question.jsonl",
        "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in rows),
    )


def source_identity() -> dict[str, str]:
    here = Path(__file__).resolve().parent

    def bundle(directory: Path) -> str:
        return hashlib.sha256(
            b"".join(f.read_bytes() for f in sorted(directory.glob("*.py")))
        ).hexdigest()

    return dict(
        agent_sha256=bundle(here.parent / "agent"),
        eval_sha256=bundle(here),
        scorer_sha256=hashlib.sha256((here / "scorer.py").read_bytes()).hexdigest(),
    )


def configured(variant: int | None) -> Settings:
    if variant is None:
        return Settings()
    choices = matrix(Path("docs/ablation.yml"))
    if not 0 <= variant < len(choices):
        raise ValueError("Unknown ablation variant")
    return Settings(**{k.lower(): v for k, v in choices[variant].items()})


def stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


async def run(args: argparse.Namespace, *, local: Embedded | None = None) -> None:
    root = args.data
    q, label_rows, audit = load(root)
    split = freeze(root, list(q), audit["manifest_sha256"])
    ids = split[args.split]
    if args.limit is not None:
        if not 0 < args.limit <= len(ids):
            raise ValueError("invalid limit")
        ids = ids[: args.limit]
    output = Path("results/eval")
    output.mkdir(exist_ok=True, parents=True)
    audit.update(
        tune=len(split["tune"]), test=len(split["test"]), kind="dataset_audit_only", model_calls=0
    )
    audit["shared_tables"] = len(
        {q[i]["file_name"] for i in split["tune"]} & {q[i]["file_name"] for i in split["test"]}
    )
    write(output / "dataset-audit.json", audit)
    print(
        "Verified public validation data",
        audit["questions"],
        "tune",
        audit["tune"],
        "held-out",
        audit["test"],
    )
    cfg = local.cfg if local else configured(args.variant)
    require_evidence = bool(getattr(args, "require_evidence", False))
    if require_evidence:
        if local and local.protocol != "codeact":
            raise ValueError("Strict execution evidence requires CodeAct")
        if any(not has_field_contract(q[i]["format"]) for i in ids):
            raise ValueError("Strict execution evidence needs unambiguous field contracts")
    conf = {
        k: getattr(cfg, k)
        for k in (
            "llm_model",
            "agent_mode",
            "context_strategy",
            "error_feedback",
            "head_chars",
            "tail_chars",
            "max_steps",
            "repeat_limit",
            "token_budget",
            "default_exec_timeout_s",
            "llm_timeout_s",
            "output_cap_bytes",
        )
    }
    conf.update(
        prompt_version=PROMPT_VERSION,
        # Keep the single-pass comparison to one factor. It has no retry to guard.
        column_matching=True,
        retry_guard_policy="check_on_retry",
        require_evidence=require_evidence,
        split=args.split,
        ids=ids,
        manifest=audit["manifest_sha256"],
        seed=split["seed"],
    )
    source = source_identity()
    conf.update(agent_sha256=source["agent_sha256"], scorer_sha256=source["scorer_sha256"])
    conf["endpoints_sha256"] = digest({"model": cfg.llm_base_url, "runtime": args.url})
    if local:
        if local.protocol not in ("codeact", "single_pass") or local.model.model != cfg.llm_model:
            raise ValueError("Invalid evaluation protocol or model")
        conf.update(
            protocol=local.protocol,
            runtime="direct-local-docker",
            serving=local.identity,
            sandbox_image=cfg.sandbox_image,
            sandbox_mem_mb=cfg.sandbox_mem_mb,
            sandbox_cpus=cfg.sandbox_cpus,
            sandbox_disk_mb=cfg.sandbox_disk_mb,
            sandbox_pids_limit=cfg.sandbox_pids_limit,
            endpoints_sha256=digest({"model": "loopback-ollama", "runtime": "local-docker"}),
            eval_sha256=source["eval_sha256"],
        )
        if not re.fullmatch(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", local.run_id) or (
            args.resume and local.run_id != args.resume
        ):
            raise ValueError("Invalid local run ID")
    if args.resume and not re.fullmatch(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", args.resume):
        raise ValueError("Resume requires the exact run directory name")
    run_id = local.run_id if local else args.resume or stamp()
    folder = output / run_id
    rows = []
    if args.resume:
        meta = read_metadata(folder, split)
        if meta["config"] != conf or (folder / "summary.json").exists():
            raise ValueError("Configuration changed or run is already complete")
        rows = verified_rows(folder, meta, q, label_rows, root, partial=True)
    else:
        meta = dict(
            config=conf,
            run_id=run_id,
            git_sha=git_sha(),
            configuration_sha256=digest(conf),
            official_test=False,
            full_holdout=args.split == "test" and ids == split["test"],
        )
    if not args.run_local:
        print("Audit only. No model or runtime requests. No performance metrics.")
        print(
            "Plan",
            cfg.llm_model,
            cfg.context_strategy,
            "total",
            len(ids),
            "verified",
            len(rows),
            "config",
            digest(conf),
        )
        return
    validate_endpoint(args.url, False)
    validate_endpoint(cfg.llm_base_url, False)
    if (
        (not local and not os.getenv("AGENTBOX_API_KEY"))
        or cfg.scripted
        or cfg.llm_model == "scripted"
    ):
        raise SystemExit("Requires an existing runtime key, real local model and no script")
    model = local.model if local else OpenAICompatClient(cfg)
    if not args.resume:
        folder.mkdir()
        write(folder / "frozen.json", meta)
    print("Run directory", folder, flush=True)
    # Refuse simultaneous writers for the same run. A hard kill may leave a
    # stale marker; inspect it and the process before resuming.
    marker = folder / ".running"
    with marker.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    try:
        if args.resume:
            if (folder / "summary.json").exists():
                raise ValueError("Run already completed")
            rows = verified_rows(folder, meta, q, label_rows, root, partial=True, recover=True)
            commit_rows(folder, rows)
        for i in ids[len(rows) :]:
            if (folder / f"trace_{i}.json").exists():
                raise ValueError(f"Uncommitted trace exists for {i}. Inspect before retry.")
            task = q[i]
            name = task["file_name"]
            payload = {k: task[k] for k in ("question", "format", "constraints")}
            payload["files"] = [name]
            if require_evidence:
                payload["require_evidence"] = True
            started = time.monotonic()
            print(f"Question {len(rows) + 1}/{len(ids)} id={i}", flush=True)
            async with local.session() if local else AsyncAgentBox(args.url) as box:
                await box.create_session()
                content = (root / "da-dev-tables" / name).read_bytes()
                await box.upload("data/" + name, content)
                events = []

                async def capture(kind: str, data: dict) -> None:
                    events.append({"type": kind, "data": data})

                if local and local.protocol == "single_pass":
                    raw = await single_pass(cfg, model, box, payload, emit=capture)
                else:
                    raw = await CodeAct(cfg, model).run(box, payload, emit=capture)
                elapsed = time.monotonic() - started
            trace = f"trace_{i}.json"
            steps = raw.pop("trace")
            row = {
                **raw,
                "id": i,
                "trace_path": trace,
                "elapsed": elapsed,
                **score(raw["answer"] if raw["status"] == "succeeded" else "", label_rows[i]),
            }
            # The atomically published trace also holds the data to recover a torn JSONL commit.
            write(
                folder / trace,
                {
                    "id": i,
                    "run_id": run_id,
                    "configuration_sha256": meta["configuration_sha256"],
                    "input_sha256": input_hash(task, content),
                    "events": events,
                    "steps": steps,
                    "question_result": row,
                },
            )
            row["trace_sha256"] = hashlib.sha256((folder / trace).read_bytes()).hexdigest()
            rows.append(row)
            commit_rows(folder, rows)
        checked = verified_rows(folder, meta, q, label_rows, root)
        write(folder / "summary.json", {**meta, **summary(checked)})
    finally:
        marker.unlink(missing_ok=True)
        if not local:
            await model.aclose()
    print(folder)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/dabench"))
    p.add_argument("--split", choices=["tune", "test"], default="tune")
    p.add_argument("--limit", type=int)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--variant", type=int, help="One zero-based entry of docs/ablation.yml")
    p.add_argument("--resume", help="Exact run id; all frozen inputs must match")
    p.add_argument("--run-local", action="store_true")
    p.add_argument("--require-evidence", action="store_true")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
