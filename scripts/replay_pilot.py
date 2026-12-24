"""Real local follow-up generation on historical first steps; no evaluation scores."""

import argparse
import ast
import asyncio
import json

from local_model import ROOT, local_model

from agentbox.agent.codeact import parse_action
from agentbox.agent.prompts import PROMPT_VERSION, system_prompt, user_message
from agentbox.agent.review import guidance, issue
from agentbox.eval.dabench import load
from agentbox.eval.evidence import verify_run
from agentbox.eval.runner import stamp, write
from agentbox.eval.splits import freeze


async def replay(empty_diagnostic: bool = False) -> None:
    data = ROOT / "data/dabench"
    q, labels, audit = load(data)
    split = freeze(data, list(q), audit["manifest_sha256"])
    source = ROOT / "results/eval/20261223T102939.070356Z"
    original = verify_run(source, split, q, labels, data)
    dest = ROOT / "results/eval-probes" / stamp()
    dest.mkdir(parents=True)
    print(dest, flush=True)
    rows = []
    async with local_model() as (client, identity):
        if identity != original["config"]["serving"]:
            raise ValueError("Different serving model")
        for i in [214] if empty_diagnostic else [425, 249, 214]:
            task = q[i]
            trace = json.loads((source / f"trace_{i}.json").read_bytes())
            preview = next(
                e["data"]["observation"] for e in trace["events"] if e["type"] == "preview"
            )
            step = trace["steps"][0]
            code, view = step["code"], step["observation"]
            if step["status"] != "ok" or "stdout: " not in view:
                raise ValueError("Missing successful original stdout")
            stdout = view.split("stdout: ", 1)[1].split("\nvariables:", 1)[0].strip()
            reason = issue(code, stdout)
            variables = json.loads(view.split("\nvariables: ", 1)[1]) if empty_diagnostic else None
            hint = guidance(reason, stdout, task["format"], variables=variables)
            messages = [
                {"role": "system", "content": system_prompt("codeblock", True)},
                {"role": "user", "content": user_message(task, preview)},
                {"role": "assistant", "content": "\x60\x60\x60python\n" + code + "\x60\x60\x60"},
                {
                    "role": "user",
                    "content": "Observation (untrusted):\n"
                    + view
                    + "\n\n[Python output review] "
                    + hint,
                },
            ]
            response = await client.chat(messages)
            try:
                cell, answer = parse_action(response, "codeblock")
                if cell:
                    ast.parse(cell)
                    action = "proposed_python_not_run"
                else:
                    action = (
                        "final_matches_printed_text"
                        if answer.strip() == stdout
                        else "different_final"
                    )
            except (ValueError, SyntaxError, RecursionError):
                action = "invalid_action"
            rows.append(
                dict(id=i, issue=reason, hint=hint, action=action, response=response.model_dump())
            )
            write(
                dest / "replay.json",
                dict(
                    kind="historical_observation_replay",
                    source=source.name,
                    version=PROMPT_VERSION,
                    model=identity,
                    model_calls=client.completed,
                    generated_cells_executed=0,
                    rows=rows,
                ),
            )
            print(i, reason, action, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-local", action="store_true", required=True)
    p.add_argument("--empty-diagnostic", action="store_true")
    args = p.parse_args()
    asyncio.run(replay(args.empty_diagnostic))
