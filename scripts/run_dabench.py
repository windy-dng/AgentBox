"""Local, sequential Qwen + isolated IPython. Default plan only; no downloads."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import traceback
from pathlib import Path
from uuid import uuid4

from local_model import ROOT, installed, local_model
from verify_local import SANDBOX, cleanup, explain, inspect_local

from agentbox.agent.ollama import LOCAL_MODEL
from agentbox.config import Settings
from agentbox.eval.ablation import matrix
from agentbox.eval.dabench import load
from agentbox.eval.embedded import Embedded
from agentbox.eval.evidence import digest, read_metadata, verify_run
from agentbox.eval.paired import paired_report
from agentbox.eval.runner import publish, run, source_identity, stamp, write
from agentbox.eval.splits import freeze
from agentbox.runtime.docker_client import local_endpoint
from agentbox.runtime.session_manager import SessionManager

DATA = Path("data/dabench")
OUT = Path("results/eval")
BATCH = Path("results/experiments")
ID = r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z"


def plan(stage: str) -> tuple[dict, tuple]:
    q, labels, audit = load(DATA)
    split = freeze(DATA, list(q), audit["manifest_sha256"])
    subset = "test" if stage == "holdout" else "tune"
    selected = split[subset][:5] if stage == "pilot" else split[subset]
    variants = matrix(Path("docs/local_ablation.yml"))
    if stage == "pilot":
        variants = variants[:4]
    if stage == "evidence":
        # Same frozen tune split, model, prompt version and budget. Never select by score.
        variants = [{**variants[0], "require_evidence": strict} for strict in (False, True)]
    return dict(
        stage=stage,
        split=subset,
        ids=selected,
        model=LOCAL_MODEL,
        groups=variants,
        manifest=audit["manifest_sha256"],
        seed=split["seed"],
    ), (split, q, labels, DATA)


def configuration(image: str, namespace: str, variant: dict) -> Settings:
    return Settings(
        **{k: v for k, v in variant.items() if k not in ("protocol", "require_evidence")},
        namespace=namespace,
        sandbox_image=image,
        agent_mode="codeblock",
        llm_model=LOCAL_MODEL,
        llm_base_url="http://127.0.0.1:11434",
        llm_api_key="",
        llm_allow_remote=False,
        llm_timeout_s=180,
        agentbox_api_keys="",
        pool_enabled=False,
        release_policy="destroy",
        sandbox_mem_mb=1024,
        sandbox_disk_mb=512,
        sandbox_pids_limit=128,
        sandbox_cpus=1,
        head_chars=2000,
        tail_chars=1000,
        token_budget=60000,
        output_cap_bytes=1048576,
        default_exec_timeout_s=30,
        default_idle_ttl_s=600,
    )


async def execute(folder: Path, info: dict, inputs: tuple, image: str) -> None:
    spec = info["plan"]
    runs = info["runs"]
    # Never start another group on changed source after a pause.
    fingerprint = source_identity()
    if info.setdefault("source", fingerprint) != fingerprint:
        raise ValueError("Evaluation source changed, start a fresh batch")
    for saved in runs:
        if (OUT / saved / "frozen.json").is_file():
            cfg = read_metadata(OUT / saved, inputs[0])["config"]
            if any(cfg.get(k) != v for k, v in fingerprint.items()):
                raise ValueError("Previous group used different source")
    baseline = configuration(image, "eval_" + uuid4().hex, spec["groups"][0])
    if baseline.scripted:
        raise ValueError("Disable AGENTBOX_SCRIPTED for evaluation")
    manager = SessionManager(baseline)
    try:
        await manager.start()
        async with local_model() as (client, identity):
            print("Verified local model", identity["model"], identity["digest"], flush=True)
            environment = dict(image=image, serving=identity)
            if info.setdefault("environment", environment) != environment:
                raise ValueError("Model or image changed. Refusing resume.")
            write(folder / "batch.json", info)
            # Untimed warm-up is excluded from per-question costs, counted separately.
            warm = await client.chat([{"role": "user", "content": "Reply only with the digit 1."}])
            if not warm.content.strip():
                raise RuntimeError("Empty warm-up response")
            write(folder / ("warmup-" + stamp() + ".json"), warm.model_dump())
            try:
                for index, (variant, run_id) in enumerate(zip(spec["groups"], runs, strict=True)):
                    if source_identity() != fingerprint:
                        raise RuntimeError("Source changed during the experiment")
                    dest = OUT / run_id
                    print(f"Group {index + 1}/{len(runs)}", variant, flush=True)
                    cfg = configuration(image, baseline.namespace, variant)
                    local = Embedded(manager, client, identity, cfg, variant["protocol"], run_id)
                    args = argparse.Namespace(
                        data=DATA,
                        split=spec["split"],
                        limit=len(spec["ids"]),
                        url="http://127.0.0.1:8000",
                        variant=None,
                        require_evidence=variant.get("require_evidence", False),
                        run_local=True,
                        resume=run_id if (dest / "frozen.json").exists() else None,
                    )
                    if (dest / "summary.json").exists():
                        # Recheck config and hashes even for a completed group during resume.
                        meta = read_metadata(dest, inputs[0])
                        if meta["config"]["ids"] != spec["ids"] or any(
                            meta["config"][k] != v for k, v in variant.items()
                        ):
                            raise ValueError("Mismatched completed group")
                    else:
                        await run(args, local=local)
                    result = verify_run(dest, *inputs)
                    print(f"Verified n={result['n']} ABQ={result['abq']:.4f}", flush=True)
                    if index:
                        publish(
                            folder / "paired.md",
                            paired_report([OUT / n for n in runs[: index + 1]], DATA),
                        )
            finally:
                info["last_process_inference"] = dict(
                    attempted=client.attempts, completed=client.completed, includes_warmup=True
                )
    finally:
        await manager.shutdown()


def identifiers(n: int) -> list[str]:
    ids = []
    while len(ids) < n:
        current = stamp()
        if current not in ids:
            ids.append(current)
    return ids


def failure_sites(exc: BaseException) -> list[str]:
    """Keep exception types and code locations only, never inputs or credential values."""
    sites = []
    while exc is not None and len(sites) < 5:
        frames = traceback.extract_tb(exc.__traceback__)
        if frames:
            f = frames[-1]
            sites.append(f"{type(exc).__name__} {Path(f.filename).name}:{f.lineno} {f.name}")
        else:
            sites.append(type(exc).__name__)
        exc = exc.__cause__ or exc.__context__
    return sites


async def main(args: argparse.Namespace) -> int:
    os.chdir(ROOT)
    if args.resume and not re.fullmatch(ID, args.resume):
        raise ValueError("Use an exact experiment ID")
    folder = BATCH / (args.resume or stamp())
    if args.resume:
        if folder.is_symlink():
            raise ValueError("Invalid experiment path")
        info = json.loads((folder / "batch.json").read_text("utf8"))
        spec, inputs = plan(args.stage)
        runs = info["runs"]
        if (
            info["plan"] != spec
            or info["id"] != folder.name
            or len(runs) != len(spec["groups"])
            or len(set(runs)) != len(runs)
            or not all(re.fullmatch(ID, n) for n in runs)
            or info["binding"] != digest(dict(plan=spec, runs=runs))
        ):
            raise ValueError("Invalid batch or changed experiment")
    else:
        spec, inputs = plan(args.stage)
        runs = identifiers(len(spec["groups"]))
        info = dict(
            id=folder.name, plan=spec, runs=runs, binding=digest(dict(plan=spec, runs=runs))
        )
    print(args.stage, len(spec["ids"]), "questions x", len(runs), "groups", flush=True)
    if not args.run_local:
        print("Plan only. No model or Docker calls.", json.dumps(spec))
        return 0
    if info.get("status") == "completed":
        print(paired_report([OUT / n for n in runs], DATA))
        return 0
    if not args.resume:
        folder.mkdir(parents=True)
    marker = folder / ".running"
    with marker.open("x", encoding="ascii") as f:
        f.write(str(os.getpid()))
    client = None
    tag = uuid4().hex
    previous = os.environ.get("AGENTBOX_VERIFY_RUN")
    info.update(status="blocked", cleanup="not_needed")
    info.pop("error", None)
    print("Experiment", folder, flush=True)
    try:
        write(folder / "batch.json", info)
        import docker

        installed()
        client = docker.DockerClient(base_url=local_endpoint(), timeout=20)
        images = inspect_local(client)
        if not images[SANDBOX]:
            raise RuntimeError("Missing local " + SANDBOX)
        print("Pinned local image", images[SANDBOX], flush=True)
        info.update(status="running", cleanup="pending", owner_tag=tag)
        os.environ["AGENTBOX_VERIFY_RUN"] = tag
        write(folder / "batch.json", info)
        await execute(folder, info, inputs, images[SANDBOX])
        info["status"] = "completed"
    except (Exception, asyncio.CancelledError) as exc:
        info.update(
            status="incomplete" if info["cleanup"] == "pending" else "blocked", error=explain(exc)
        )
        print("Stopped:", info["error"], failure_sites(exc), file=sys.stderr)
    finally:
        if previous is None:
            os.environ.pop("AGENTBOX_VERIFY_RUN", None)
        else:
            os.environ["AGENTBOX_VERIFY_RUN"] = previous
        if client is not None:
            try:
                if info["cleanup"] == "pending":
                    cleanup(client, tag)
                    info["cleanup"] = "completed"
            except Exception as exc:
                info.update(status="incomplete", cleanup=explain(exc))
            finally:
                client.close()
        info["updated_at"] = stamp()
        write(folder / "batch.json", info)
        marker.unlink(missing_ok=True)
    print(info["status"], "cleanup", info["cleanup"], folder, flush=True)
    if info["status"] != "completed":
        print(f"Resume with --run-local --stage {args.stage} --resume {folder.name}")
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-local", action="store_true")
    parser.add_argument(
        "--stage", choices=("pilot", "tune", "holdout", "evidence"), default="pilot"
    )
    parser.add_argument("--resume")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
