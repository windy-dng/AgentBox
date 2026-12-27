"""Exercise the two default CodeAct guards on a controlled sales CSV and local Qwen."""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
from uuid import uuid4

from column_diagnostics import data
from local_model import ROOT, local_model
from run_dabench import SANDBOX, configuration, matrix
from sales_diagnostics import TASK, DemoModel

from agentbox.agent.codeact import CodeAct
from agentbox.agent.prompts import PROMPT_VERSION
from agentbox.eval.embedded import LocalSession
from agentbox.eval.runner import source_identity, stamp, write
from agentbox.runtime.session_manager import SessionManager

PARTIAL = """import pandas as pd
df = pd.read_csv('/workspace/data/sales.csv')
key = column_keys(df, 'amount')
df[key] *= 100
raise ValueError('demo interruption after unit conversion')
"""
DUPLICATE = "df[key] *= 100\nprint(df[key].sum())\n"


def requests_lookup(step: dict) -> bool:
    """Report call syntax in executed proposals only. It does not prove branch coverage."""
    if "observation" not in step:
        return False
    try:
        tree = ast.parse(step.get("code", ""))
    except (SyntaxError, ValueError, RecursionError):
        return False
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "column_keys"
        for n in ast.walk(tree)
    )


async def trial(cfg, client, box, inject: bool, private) -> dict:
    model = DemoModel(client, "normal")
    if inject:
        model.fixed = [f"```python\n{code}```" for code in (PARTIAL, DUPLICATE)]
    result = await CodeAct(cfg, model).run(
        box, TASK.model_dump(exclude_none=True), inputs={"sales.csv": data()}
    )
    steps = result["trace"]
    write(private, {"result": result, "actions": model.steps})
    statuses = [s["status"] for s in steps]
    if not result["column_helper_ready"] or not result["retry_guard"]:
        raise ValueError("Default controls were not ready")
    if inject and (statuses[:2] != ["error", "retry_blocked"] or "observation" in steps[1]):
        raise ValueError("The controlled fault was not reproduced")
    real = [m for m in model.steps if m["source"] == "local_qwen"]
    if not real or len(steps) != len(real) + (2 if inject else 0):
        raise ValueError("Unexpected number of model calls")
    return dict(
        injected_actions=len(steps) - len(real),
        model_calls=len(real),
        statuses=statuses,
        model_lookup_syntax_steps=[
            s["step"]
            for s, m in zip(steps, model.steps, strict=True)
            if m["source"] == "local_qwen" and requests_lookup(s)
        ],
        code_runs=sum("observation" in s for s in steps),
        blocked=result["retry_block_count"],
        verification=result["verification"],
        evidence_step=result["evidence_step"],
        error=result["error"],
        passed=result["status"] == "succeeded" and result["verification"] == "group_sum_matched",
        usage=[m["provider_usage"] for m in real],
    )


async def run() -> bool:
    variant = matrix(ROOT / "docs/local_ablation.yml")[0]
    cfg = configuration(SANDBOX, "guards_" + uuid4().hex, variant)
    if cfg.scripted:
        raise ValueError("A real, preinstalled model is required")
    out = ROOT / "results/evidence" / ("guards-" + stamp() + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        complete=False,
        source=source_identity(),
        prompt_version=PROMPT_VERSION,
        fixture_sha256=hashlib.sha256(data()).hexdigest(),
        cases=[],
    )
    manager = SessionManager(cfg)
    print("Local report", out.name, flush=True)
    try:
        await manager.start()
        report["image"] = manager.docker.image
        async with local_model() as (client, identity):
            report["model"] = identity
            write(out, report)
            for inject in [False, True]:
                async with LocalSession(manager) as box:
                    await box.create_session()
                    await box.upload("data/sales.csv", data())
                    label = "injected" if inject else "normal"
                    private = out.with_name(out.stem + "-" + label + ".private.json")
                    case = await trial(cfg, client, box, inject, private)
                    case["trace_sha256"] = hashlib.sha256(private.read_bytes()).hexdigest()
                report["cases"].append(case)
                write(out, report)
                print(json.dumps(case), flush=True)
            if sum(c["model_calls"] for c in report["cases"]) != client.completed:
                raise ValueError("Provider count differs")
            if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
                raise RuntimeError("Remaining sessions in this trial")
    finally:
        await manager.shutdown()
    report["complete"] = True
    write(out, report)
    return all(case["passed"] for case in report["cases"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-local", action="store_true")
    if p.parse_args().run_local:
        raise SystemExit(int(not asyncio.run(run())))
    print(
        json.dumps(
            dict(
                mode="plan",
                column_matching=True,
                retry_guard=True,
                injected_actions=[0, 2],
                model_calls=0,
                bytes=len(data()),
            )
        )
    )
