"""Probe real first actions on fixed public tune inputs. No generated code execution."""

import argparse
import ast
import asyncio
import hashlib
import io
import json
from contextlib import redirect_stdout

from local_model import ROOT, local_model

from agentbox.agent.codeact import parse_action
from agentbox.agent.context import ContextStrategy, observation
from agentbox.agent.prompts import PROMPT_VERSION, _agentbox_preview, system_prompt, user_message
from agentbox.eval.dabench import load
from agentbox.eval.runner import stamp, write
from agentbox.eval.splits import freeze


async def probe(limit: int, legacy: bool) -> None:
    data = ROOT / "data/dabench"
    questions, _, audit = load(data)
    ids = freeze(data, list(questions), audit["manifest_sha256"])["tune"][:limit]
    folder = ROOT / "results" / "eval-probes" / stamp()
    folder.mkdir(parents=True)
    print(folder, flush=True)
    async with local_model() as (model, identity):
        rows = []
        meta = dict(
            kind="first_action_only_no_execution",
            model=identity,
            prompt_version="agentbox-codeact-v1.0" if legacy else PROMPT_VERSION,
            split="tune",
            ids=ids,
            manifest=audit["manifest_sha256"],
            generated_cells_executed=0,
            rows=rows,
        )
        for i in ids:
            q = questions[i]
            with redirect_stdout(io.StringIO()) as preview:
                _agentbox_preview([q["file_name"]], str(data / "da-dev-tables") + "/")
            view = observation(
                dict(status="ok", stdout=preview.getvalue()),
                ContextStrategy.STRUCTURED,
                feedback=True,
                head=2000,
                tail=1000,
            )
            payload = {k: q[k] for k in ("question", "format", "constraints")}
            messages = [
                dict(
                    role="system",
                    content=system_prompt(
                        "codeblock", True, first_cell=not legacy, version=meta["prompt_version"]
                    ),
                ),
                dict(role="user", content=user_message(payload, view)),
            ]
            result = await model.chat(messages)
            action = "invalid"
            try:
                cell, _ = parse_action(result, "codeblock")
                if cell:
                    ast.parse(cell)
                    action = "python_syntax_ok"
                else:
                    action = "direct_answer"
            except (ValueError, SyntaxError, RecursionError):
                pass
            row = dict(
                id=i,
                action=action,
                response=result.model_dump(),
                request_sha256=hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
            )
            rows.append(row)
            write(
                folder / "probe.json",
                dict(**meta, model_calls=model.completed, complete=len(rows) == len(ids)),
            )
            print(i, action, result.usage, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", default=5, type=int, choices=range(1, 6))
    p.add_argument("--run-local", action="store_true", required=True)
    p.add_argument("--legacy-prompt", action="store_true")
    args = p.parse_args()
    asyncio.run(probe(args.limit, args.legacy_prompt))
