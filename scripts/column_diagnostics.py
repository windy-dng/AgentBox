"""Pair two Qwen repairs after the same injected KeyError on a copy of the sales fixture."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from uuid import uuid4

from local_model import ROOT, local_model
from run_dabench import SANDBOX, configuration, matrix
from sales_diagnostics import CELL, DemoModel, sample

from agentbox.agent.codeact import CodeAct
from agentbox.agent.group_sums import GroupSumCheck
from agentbox.api.schemas import Job
from agentbox.eval.embedded import LocalSession
from agentbox.eval.runner import source_identity, stamp, write
from agentbox.runtime.session_manager import SessionManager


def data() -> bytes:
    # The file on disk is never modified. Keep the code expecting 'amount'.
    return sample().replace(b"month,amount\n", b"month,amount \n", 1)


async def probe(settings, client, box, enabled: bool) -> dict:
    inputs = {"sales.csv": data()}
    job = Job(
        question="读取 sales.csv，按地区汇总全部销售额，返回第一名地区、前两名总额和差额。",
        files=list(inputs),
        group_sum_check=GroupSumCheck(group_by="region", value="amount "),
        column_hints=enabled,
        max_steps=6,
    )
    model = DemoModel(client, "normal")
    model.fixed = [f"```python\n{CELL}```"]
    result = await CodeAct(settings, model).run(
        box, job.model_dump(exclude_none=True), inputs=inputs
    )
    first = result["trace"][0]
    if first["status"] != "error" or "KeyError" not in first["observation"]:
        raise RuntimeError("Did not reproduce the intended KeyError")
    if first.get("column_hint") != ("whitespace" if enabled else None):
        raise RuntimeError("Unexpected diagnostic on the first execution")
    calls = [step for step in model.steps if step["source"] == "local_qwen"]
    if not calls or len(calls) + 1 != len(result["trace"]):
        raise RuntimeError("Unexpected number of model turns")
    return {
        "column_hints": enabled,
        "injected_actions": 1,
        "model_calls": len(calls),
        "verified": result["verification"] == "group_sum_matched",
        "failure": result["error"],
        "execution_errors_including_injected": result["execution_errors"],
        "turn_statuses": [r["status"] for r in result["trace"]],
        "hints": [r["column_hint"] for r in result["trace"] if "column_hint" in r],
        "fields": result["answers"],
        "usage": [step["provider_usage"] for step in calls],
    }


async def run() -> bool:
    variant = matrix(ROOT / "docs/local_ablation.yml")[0]
    cfg = configuration(SANDBOX, "columns_" + uuid4().hex, variant)
    if cfg.scripted:
        raise ValueError("Disable scripted mode")
    out = ROOT / "results/evidence" / ("columns-" + stamp() + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    print("Local report", out.name, flush=True)
    report = {
        "source": source_identity(),
        "fixture_sha256": hashlib.sha256(data()).hexdigest(),
        "complete": False,
        "cases": [],
    }
    manager = SessionManager(cfg)
    try:
        await manager.start()
        report["image"] = manager.docker.image
        async with local_model() as (client, identity):
            report["model"] = identity
            for enabled in (False, True):
                async with LocalSession(manager) as session:
                    await session.create_session()
                    await session.upload("data/sales.csv", data())
                    case = await probe(cfg, client, session, enabled)
                report["cases"].append(case)
                write(out, report)
                print(
                    "hints",
                    enabled,
                    "verified",
                    case["verified"],
                    "calls",
                    case["model_calls"],
                    flush=True,
                )
            if client.completed != sum(r["model_calls"] for r in report["cases"]):
                raise RuntimeError("Real model call count mismatch")
            if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
                raise RuntimeError("Diagnostic sandbox cleanup incomplete")
    finally:
        await manager.shutdown()
    report["complete"] = True
    write(out, report)
    return report["cases"][1]["verified"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-local", action="store_true")
    args = p.parse_args()
    if not args.run_local:
        print(
            json.dumps(
                {
                    "mode": "plan",
                    "model_calls": 0,
                    "bytes": len(data()),
                    "column_hints": [False, True],
                }
            )
        )
        return 0
    return 0 if asyncio.run(run()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
