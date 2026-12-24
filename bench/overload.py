"""Task submission pressure at twice a separately measured concurrency; never changes server settings."""

from argparse import Namespace
from typing import Any

from .common import command, make_client, measure

QUESTION = {"question": "Calculate 6 * 7 using Python", "format": "@answer[value]", "files": []}


async def run(args: Namespace, meta: dict, runtime: Any, workers: list) -> dict:
    clients = make_client(args)
    try:

        async def submit() -> dict:
            reply = await clients.submit_task(QUESTION)
            return {"task_id": reply["task_id"]}

        c = 2 * args.saturation
        if c > args.n:
            raise ValueError("--n must be at least twice the saturation concurrency")
        return {
            "cases": [await measure(submit, args.n, c, args.timeout)],
            "unit": "submission only; accepted tasks continue asynchronously",
        }
    finally:
        await clients.aclose()


if __name__ == "__main__":
    command("overload", 200, run)
