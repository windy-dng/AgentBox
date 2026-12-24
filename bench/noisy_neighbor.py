"""Bounded, controlled CPU and memory load in one isolated kernel. Run on a dedicated stack."""

import asyncio
from argparse import Namespace
from typing import Any

from .common import command, make_client, measure, release
from .execute_throughput import iteration

# One bounded block at a time, never exceed the sandbox's configured limit.
NEIGHBOR = """import time
noise_block = bytearray(32 * 1024 * 1024)
noise_stop = time.monotonic()+1.5
while time.monotonic()<noise_stop:
    sum(range(2500))
del noise_block
print('finished')"""


async def run(args: Namespace, meta: dict, runtime: Any, workers: list) -> dict:
    if args.n < args.concurrency:
        raise ValueError("N below requested concurrency")

    async def trial() -> dict:
        return await measure(lambda: iteration(args), args.n, args.concurrency, args.timeout)

    baseline = await trial()
    result: dict[str, Any] = {"cases": [baseline], "p99_degradation": None}
    if not args.with_interference:
        return result
    neighbor = make_client(args)
    try:
        await neighbor.create_session()
        stop = asyncio.Event()
        started = asyncio.Event()
        elapsed = []

        async def work() -> None:
            while not stop.is_set():
                observation = await neighbor.execute(NEIGHBOR)
                if observation["status"] != "ok" or observation["stdout"].strip() != "finished":
                    raise RuntimeError("Could not verify neighbor activity")
                elapsed.append(observation["duration_ms"])
                started.set()

        job = asyncio.create_task(work())
        try:
            await asyncio.wait_for(started.wait(), timeout=args.timeout)
            test = await trial()
        finally:
            stop.set()
            await job
        result["cases"].append(test)
        result["neighbor_duration_ms"] = elapsed
        p99_old = baseline["median"]["p99_ms"]
        p99_new = test["median"]["p99_ms"]
        if p99_old and p99_new is not None:
            result["p99_degradation"] = p99_new / p99_old - 1
    finally:
        await release(neighbor)
    return result


if __name__ == "__main__":
    command("noisy_neighbor", 20, run)
