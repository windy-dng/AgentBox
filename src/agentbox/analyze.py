"""Single-user local analysis. The host only orchestrates, never executes generated code."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from agentbox.agent.codeact import CodeAct
from agentbox.agent.group_sums import GroupSumCheck, reference
from agentbox.agent.llm_client import OpenAICompatClient, validate_endpoint
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.datasets import validate_dataset
from agentbox.errors import BoxError
from agentbox.queue.checkpoint import load_inputs
from agentbox.sdk import AsyncAgentBox


def add_check_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--column-matching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Provide unique whitespace-aware column selection in file tasks (default on)",
    )
    parser.add_argument(
        "--retry-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Block repeated arithmetic on a possibly modified column (default on)",
    )
    parser.add_argument(
        "--column-hints", action="store_true", help="Explain whitespace-related pandas KeyErrors"
    )
    parser.add_argument(
        "--require-evidence", action="store_true", help="Require matching @field stdout"
    )
    parser.add_argument(
        "--check-group-sums",
        nargs=2,
        metavar=("GROUP_BY", "VALUE"),
        help="Independently verify top-two sums for one UTF-8 CSV with integer values",
    )


def analysis_job(args: argparse.Namespace) -> Job:
    check = args.check_group_sums
    return Job(
        question=args.question,
        files=args.files,
        format=args.format,
        require_evidence=args.require_evidence,
        column_hints=args.column_hints,
        column_matching=args.column_matching,
        retry_guard=args.retry_guard,
        group_sum_check=GroupSumCheck(group_by=check[0], value=check[1]) if check else None,
    )


def input_report(job: Job, inputs: dict[str, bytes]) -> dict:
    report = dict(
        mode="input_check_only",
        model_calls=0,
        files=len(inputs),
        bytes=sum(map(len, inputs.values())),
    )
    if job.group_sum_check:
        ref = reference(
            job.group_sum_check, inputs[job.files[0]], column_matching=job.column_matching
        )
        report["group_sum_check"] = {"rows": ref.rows, "groups": ref.groups}
    return report


def public_answer(result: dict) -> dict:
    names = (
        "status",
        "answer",
        "error",
        "verification",
        "evidence_step",
        "evidence_corrections",
        "group_sum_check",
        "steps",
        "execution_errors",
        "column_hint_count",
        "column_helper_ready",
        "retry_guard",
        "retry_block_count",
        "format_corrections",
        "usage",
        "usage_complete",
    )
    return {k: result[k] for k in names if k in result}


def prepare(folder: Path, job: Job, limit: int) -> dict[str, bytes]:
    if not job.question.strip() or not job.files or not folder.is_dir():
        raise ValueError("Supply a question, input directory and files")
    if any(Path(name).name != name for name in job.files):
        raise ValueError("Use plain filenames inside --directory")
    inputs = load_inputs(folder, job.files, limit)
    for name, data in inputs.items():
        validate_dataset(name, data)
    return inputs


async def analyze(job: Job, inputs: dict[str, bytes], cfg: Settings, url: str) -> dict:
    validate_endpoint(url, False)
    validate_endpoint(cfg.llm_base_url, False)
    if cfg.scripted or not os.getenv("AGENTBOX_API_KEY") or not cfg.llm_api_key:
        raise ValueError("Requires real local model and existing runtime/model keys")
    model = OpenAICompatClient(cfg)
    try:
        async with AsyncAgentBox(url) as box:
            await box.create_session()
            for name, content in inputs.items():
                await box.upload("data/" + name, content)
            result = await CodeAct(cfg, model).run(
                box, job.model_dump(exclude_none=True), inputs=inputs
            )
            # This short-lived path does not retain the session, traces or chart files.
            return public_answer(result)
    finally:
        await model.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--format")
    add_check_options(p)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--run-local", action="store_true", help="Call loopback Runtime and model")
    args = p.parse_args()
    try:
        cfg = Settings()
        job = analysis_job(args)
        inputs = prepare(args.directory, job, cfg.max_file_bytes)
        if not args.run_local:
            print(json.dumps(input_report(job, inputs)))
            return
        result = asyncio.run(analyze(job, inputs, cfg, args.url))
    except BoxError as exc:
        p.error(f"{exc.code} - {exc.message}")
    except (ValueError, OSError) as exc:
        p.error(f"{type(exc).__name__}: check local settings, files, keys and service readiness")
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "succeeded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
