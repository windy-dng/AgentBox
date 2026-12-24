"""Run separately on stacks with and without pooling. Record observed source, not a guessed label."""

import time
from argparse import Namespace
from typing import Any

from .common import command, make_client, measure, percentile, release


async def run(args: Namespace, meta: dict, runtime: Any, workers: list) -> dict:
    async def iteration() -> dict:
        client = make_client(args)
        try:
            before = time.perf_counter()
            info = await client.create_session()
            ms = (time.perf_counter() - before) * 1000
            return {"ms": ms, "source": info["acquire_source"], "server_ms": info.get("acquire_ms")}
        finally:
            await release(client)

    case = await measure(iteration, args.n, 1, args.timeout)
    for rnd in case["rounds"]:
        rnd["by_source"] = {}
        for source in ("warm", "cold"):
            samples = [row["ms"] for row in rnd["records"] if row.get("source") == source]
            rnd["by_source"][source] = {
                "n": len(samples),
                **{f"p{q}_ms": percentile(samples, q / 100) for q in (50, 95, 99)},
            }
    return {"cases": [case]}


if __name__ == "__main__":
    command("session_latency", 200, run)
