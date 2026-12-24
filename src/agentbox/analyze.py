"""Single-user local analysis. The host only orchestrates, never executes generated code."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from agentbox.agent.codeact import CodeAct
from agentbox.agent.llm_client import OpenAICompatClient, validate_endpoint
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.datasets import validate_dataset
from agentbox.errors import BoxError
from agentbox.queue.checkpoint import load_inputs
from agentbox.sdk import AsyncAgentBox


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
            result = await CodeAct(cfg, model).run(box, job.model_dump(exclude_none=True))
            # This short-lived path does not retain the session, traces or chart files.
            return {
                k: result[k]
                for k in (
                    "status",
                    "answer",
                    "error",
                    "verification",
                    "steps",
                    "execution_errors",
                    "format_corrections",
                )
            }
    finally:
        await model.aclose()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--format")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--run-local", action="store_true", help="Call loopback Runtime and model")
    args = p.parse_args()
    try:
        cfg = Settings()
        job = Job(question=args.question, files=args.files, format=args.format)
        inputs = prepare(args.directory, job, cfg.max_file_bytes)
        if not args.run_local:
            print(
                json.dumps(
                    {
                        "mode": "input_check_only",
                        "model_calls": 0,
                        "files": len(inputs),
                        "bytes": sum(map(len, inputs.values())),
                    }
                )
            )
            return
        result = asyncio.run(analyze(job, inputs, cfg, args.url))
    except (BoxError, ValueError, OSError) as exc:
        p.error(f"{type(exc).__name__}: check local settings, files, keys and service readiness")
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] != "succeeded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
