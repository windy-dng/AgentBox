"""End-to-end session throughput. One checked groupby per session."""

from argparse import Namespace
from typing import Any

from .common import command, make_client, measure, release

GROUPBY = """import pandas as pd
frame = pd.DataFrame({'key':[i%10 for i in range(10000)],'n':range(10000)})
print(int(frame.groupby('key')['n'].sum().sum()))"""


async def iteration(args: Namespace) -> dict:
    client = make_client(args)
    try:
        info = await client.create_session()
        value = await client.execute(GROUPBY)
        status = value["status"]
        if status == "ok" and value["stdout"].strip() != "49995000":
            status = "wrong_output"
        return {
            "status": status,
            "timeout": status == "timeout",
            "exec_ms": value["duration_ms"],
            "source": info["acquire_source"],
        }
    finally:
        await release(client)


def knee(cases: list[dict]) -> int | None:
    """First previous concurrency where doubling improves median successful throughput <10%."""
    for prev, cur in zip(cases, cases[1:]):
        old = prev["median"]["successful_per_second"]
        new = cur["median"]["successful_per_second"]
        if old and new is not None and new < 1.10 * old:
            return prev["concurrency"]
    return None


async def run(args: Namespace, meta: dict, runtime: Any, workers: list) -> dict:
    cases = []
    for c in (1, 2, 4, 8, 16, 32, 64):
        if args.n >= c:
            cases.append(await measure(lambda: iteration(args), args.n, c, args.timeout))
    return {
        "cases": cases,
        "saturation": knee(cases),
        "unit": "one checked execution and one session per success",
    }


if __name__ == "__main__":
    command("execute_throughput", 128, run)
