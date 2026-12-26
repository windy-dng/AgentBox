"""A normal Qwen run and two controlled faults on the fixed public sales example.

Faults substitute the first two replies only. Later calls use the real local
model, with no label, expected value, or canned repair added to its messages.
No model service or container is started unless --run-local is explicit.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from local_model import ROOT, local_model
from run_dabench import SANDBOX, configuration, matrix

from agentbox.agent.codeact import CodeAct, State
from agentbox.agent.group_sums import GroupSumCheck
from agentbox.agent.llm_client import LLMClient, LLMResponse
from agentbox.agent.prompts import PROMPT_VERSION
from agentbox.api.schemas import Job
from agentbox.eval.embedded import LocalSession
from agentbox.eval.runner import source_identity, stamp, write
from agentbox.runtime.session_manager import SessionManager

SCENARIOS = ("normal", "copy_error", "calculation_error")
CSV_HASH = "ab5d735b76844287adf06a1a4f981af50605c136c0b0881930a5ce50a21dccc7"
TASK = Job(
    files=["sales.csv"],
    question=(
        "用 sales.csv 全部记录，按 region 汇总 amount。销售总额最高的地区是哪个？"
        "给出该地区、两个地区各自的总额（按第一、第二名排序），以及两者的差额。"
    ),
    group_sum_check=GroupSumCheck(group_by="region", value="amount"),
)
CELL = """import pandas as pd
df = pd.read_csv('/workspace/data/sales.csv')
totals = df.groupby('region')['amount'].sum().sort_values(ascending=False)
gap = totals.iloc[0] - totals.iloc[1]
print(f"@region[{totals.index[0]}]")
print(f"@first[{totals.iloc[0]}]")
print(f"@second[{totals.iloc[1]}]")
print(f"@gap[{gap}]")
"""
BAD_ANSWER = "FINAL ANSWER:\n@region[East]\n@first[52]\n@second[43]\n@gap[10]"


def sample() -> bytes:
    path = ROOT / "examples" / "sales.csv"
    if path.is_symlink() or path.stat().st_size > 256:
        raise ValueError("Expected the unmodified repository fixture")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != CSV_HASH:
        raise ValueError("Expected the unmodified repository fixture")
    return data


class DemoModel:
    def __init__(self, client: LLMClient, scenario: str):
        if scenario not in SCENARIOS:
            raise ValueError("Unknown demo")
        self.client = client
        self.model = "sales-diagnostic-" + scenario
        self.steps: list[dict] = []
        self.fixed: list[str] = []
        if scenario != "normal":
            code = CELL
            if scenario == "calculation_error":
                code = code.replace("gap = totals", "gap = 1 + totals")
            self.fixed = [f"```python\n{code}```", BAD_ANSWER]

    async def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        injected = bool(self.fixed)
        if injected:
            reply = LLMResponse(content=self.fixed.pop(0))
        else:
            reply = await self.client.chat(messages, tools)
        self.steps.append(
            {
                "source": "injected" if injected else "local_qwen",
                "messages_before": len(messages),
                "provider_usage": reply.usage if not injected else None,
            }
        )
        return reply

    async def aclose(self) -> None:
        # The surrounding context owns the model service across all three cases.
        pass


def checkpoint_view(state: State) -> dict:
    return {
        "step": state.steps,
        "messages": len(state.messages),
        "codes": len(state.codes),
        "statuses": state.code_statuses,
        "digests": len(state.replay_digests),
        "variables": len(state.var_summaries),
        "evidence_retry": state.evidence_correction_used,
        "usage_complete": state.usage_complete,
        "finished": bool(state.final),
    }


async def run_case(cfg, client, box, data: bytes, scenario: str) -> dict:
    model = DemoModel(client, scenario)
    snapshots = []

    async def save(record: dict) -> None:
        snapshots.append(checkpoint_view(State.model_validate(record)))

    result = await CodeAct(cfg, model).run(
        box, TASK.model_dump(exclude_none=True), inputs={"sales.csv": data}, checkpoint=save
    )
    for turn, step in zip(result["trace"], model.steps, strict=True):
        step["status"] = turn["status"]
        step["has_output_fields"] = "stdout_fields_sha256" in turn
    expected_issue = {
        "copy_error": "evidence_mismatch",
        "calculation_error": "group_sum_mismatch",
    }.get(scenario)
    if expected_issue and (len(model.steps) < 2 or model.steps[1]["status"] != expected_issue):
        raise RuntimeError("Fault did not reach the intended check")
    matched = result["status"] == "succeeded" and result["verification"] == "group_sum_matched"
    return dict(
        scenario=scenario,
        passed=matched,
        execution_errors=result["execution_errors"],
        error=result["error"],
        verification=result["verification"],
        evidence_step=result["evidence_step"],
        corrections=result["evidence_corrections"],
        fields=result["answers"] if matched else {},
        injected=sum(s["source"] == "injected" for s in model.steps),
        model_calls=sum(s["source"] == "local_qwen" for s in model.steps),
        steps=model.steps,
        checkpoints=snapshots,
    )


async def run_local(data: bytes, out: Path) -> bool:
    variant = matrix(ROOT / "docs/local_ablation.yml")[0]
    cfg = configuration(SANDBOX, "diagnostic_" + uuid4().hex, variant)
    if cfg.scripted:
        raise ValueError("This diagnostic needs the real local model")
    manager = SessionManager(cfg)
    report = dict(
        fixture_sha256=CSV_HASH,
        prompt_version=PROMPT_VERSION,
        source=source_identity(),
        complete=False,
        cases=[],
    )
    try:
        await manager.start()
        report["image"] = manager.docker.image
        async with local_model() as (client, identity):
            report["model"] = identity
            for scenario in SCENARIOS:
                async with LocalSession(manager) as box:
                    await box.create_session()
                    await box.upload("data/sales.csv", data)
                    case = await run_case(cfg, client, box, data, scenario)
                report["cases"].append(case)
                write(out, report)
                print(
                    scenario, case["verification"], case["model_calls"], "model calls", flush=True
                )
            if client.completed != sum(c["model_calls"] for c in report["cases"]):
                raise RuntimeError("Model call count mismatch")
            if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
                raise RuntimeError("Diagnostic sandbox cleanup incomplete")
    finally:
        await manager.shutdown()
    report["complete"] = True
    write(out, report)
    return all(case["passed"] for case in report["cases"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-local", action="store_true")
    args = p.parse_args()
    data = sample()
    if not args.run_local:
        print(json.dumps(dict(mode="plan", scenarios=SCENARIOS, model_calls=0, bytes=len(data))))
        return 0
    out = ROOT / "results/evidence" / ("sales-" + stamp() + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    print("Local report", out, flush=True)
    return 0 if asyncio.run(run_local(data, out)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
