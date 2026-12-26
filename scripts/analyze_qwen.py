"""Analyze one controlled CSV/XLSX question with local Ollama + private Docker kernel."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from local_model import ROOT, local_model
from run_dabench import SANDBOX, configuration, explain, matrix

from agentbox.agent.codeact import CodeAct
from agentbox.analyze import add_check_options, analysis_job, input_report, prepare, public_answer
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.eval.embedded import LocalSession
from agentbox.runtime.session_manager import SessionManager


async def analyze(job: Job, inputs: dict[str, bytes], cfg: Settings) -> dict:
    if cfg.scripted:
        raise ValueError("Real local model required")
    manager = SessionManager(cfg)
    try:
        # Runtime.open inspects the preinstalled image and pins its ID; no pull.
        await manager.start()
        async with local_model() as (model, identity), LocalSession(manager) as box:
            await box.create_session()
            for name, content in inputs.items():
                await box.upload("data/" + name, content)
            raw = await CodeAct(cfg, model).run(
                box, job.model_dump(exclude_none=True), inputs=inputs
            )
            return dict(
                **public_answer(raw),
                model=identity["model"],
                code_runs=sum("observation" in turn for turn in raw["trace"]),
            )
    finally:
        await manager.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--format")
    add_check_options(parser)
    parser.add_argument("--run-local", action="store_true")
    args = parser.parse_args()
    try:
        variant = matrix(ROOT / "docs/local_ablation.yml")[0]
        cfg = configuration(SANDBOX, "analysis_" + uuid4().hex, variant)
        job = analysis_job(args)
        inputs = prepare(args.directory, job, cfg.max_file_bytes)
        if not args.run_local:
            print(json.dumps(input_report(job, inputs)))
            return 0
        result = asyncio.run(analyze(job, inputs, cfg))
    except BoxError as exc:
        parser.error(f"{exc.code} - {exc.message}")
    except Exception as exc:
        parser.error(explain(exc))
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] != "succeeded")


if __name__ == "__main__":
    raise SystemExit(main())
