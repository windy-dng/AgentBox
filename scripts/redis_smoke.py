"""Opt-in Redis 7 command smoke, not a Python worker or reliability test.

python scripts/redis_smoke.py                # print plan only, no subprocess
python scripts/redis_smoke.py --run-local    # one ephemeral Docker container
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMAGE = "redis:7-alpine"
STREAM = "tasks:interactive"
CHECKS = (
    "group",
    "add",
    "read",
    "claim",
    "ack",
    "ack_again",
    "set_first",
    "set_duplicate",
    "get",
    "ttl",
)
LIMITATION = "Checks redis-cli replies in one isolated Redis instance. Does not validate the Python queue, worker takeover or production durability."
# Fixed POSIX shell runs *inside* the Alpine image, never on the host.
# No host path, model data, user payload, credentials or service endpoints are interpolated.
INNER = """
redis-server --bind 127.0.0.1 --port 6379 --save '' --appendonly no --dir /data --loglevel warning >/dev/null &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
i=0
until [ "$(redis-cli --raw PING 2>/dev/null || true)" = PONG ]; do
    i=$((i+1))
    [ "$i" -lt 40 ] && kill -0 "$server" || exit 10
    sleep .1
done
check() { redis-cli -2 --json "$@"; }
check XGROUP CREATE tasks:interactive workers 0 MKSTREAM
check XADD tasks:interactive 1-0 task_id sample
check XREADGROUP GROUP workers first COUNT 1 STREAMS tasks:interactive '>'
check XAUTOCLAIM tasks:interactive workers second 0 0-0 COUNT 1
check XACK tasks:interactive workers 1-0
check XACK tasks:interactive workers 1-0
check SET idem:smoke first NX EX 86400
check SET idem:smoke second NX EX 86400
check GET idem:smoke
check TTL idem:smoke
"""


def ensure_local(endpoint: str) -> None:
    # Accept only well-known local pipes and absolute Unix sockets.
    if re.fullmatch(
        r"npipe:////\./pipe/(docker_engine|dockerDesktopLinuxEngine)", endpoint, re.IGNORECASE
    ):
        return
    if re.fullmatch(r"unix:///[^\\:\r\n?#]+/docker\.sock", endpoint) and ".." not in endpoint.split(
        "/"
    ):
        return
    raise ValueError("Local Unix socket or Docker Desktop Linux named pipe required")


def local_cli(context: str, endpoint: str) -> list[str]:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", context):
        raise ValueError("Unexpected Docker context")
    ensure_local(endpoint)
    # Pin the inspected local daemon rather than following a context switched mid-run.
    return ["docker", "--host", endpoint]


def run_command(context: str, endpoint: str, image_id: str) -> list[str]:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("Missing or invalid local Redis image ID")
    return [
        *local_cli(context, endpoint),
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "--user=redis",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--cpus=0.5",
        "--memory=128m",
        "--memory-swap=128m",
        "--tmpfs=/data:rw,nosuid,nodev,noexec,size=8m,mode=1777",
        "--entrypoint=/bin/sh",
        image_id,
        "-eu",
        "-c",
        INNER,
    ]


def parse_replies(stdout: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    if len(lines) != len(CHECKS):
        raise ValueError("Unexpected response count from redis-cli")
    try:
        actual = {label: json.loads(line) for label, line in zip(CHECKS, lines, strict=True)}
    except json.JSONDecodeError as exc:
        raise ValueError("Expected one JSON value per redis-cli response") from exc
    items = [["1-0", ["task_id", "sample"]]]
    expected = {
        "group": "OK",
        "add": "1-0",
        "read": [[STREAM, items]],
        "claim": ["0-0", items, []],
        "ack": 1,
        "ack_again": 0,
        "set_first": "OK",
        "set_duplicate": None,
        "get": "first",
    }
    for label, value in expected.items():
        if type(actual[label]) is not type(value) or actual[label] != value:
            raise ValueError(f"Redis {label} reply did not match")
    if type(actual["ttl"]) is not int or not 86300 <= actual["ttl"] <= 86400:
        raise ValueError("Redis ttl out of range")
    return actual


def command(argv: list[str], timeout: int = 8) -> str:
    env = os.environ.copy()
    # Do not pass credentials to the container or resolve a remote daemon.
    for key in ("DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        env.pop(key, None)
    proc = subprocess.run(
        argv, env=env, timeout=timeout, capture_output=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode:
        raise RuntimeError(f"Docker returned exit code {proc.returncode}")
    return proc.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-local",
        action="store_true",
        help="Permit a short-lived offline container from the local redis:7-alpine image",
    )
    opts = parser.parse_args(argv)
    if not opts.run_local:
        print(
            "Plan only. Use --run-local to check Redis 7 Streams and SET NX EX in one disposable offline container. No pulls, ports or bind mounts."
        )
        return 0
    start = datetime.now(timezone.utc)
    report = {"started_at": start.isoformat(), "scope": LIMITATION, "image": IMAGE, "passed": False}
    stage = "context"
    try:
        if os.getenv("DOCKER_HOST"):
            ensure_local(os.environ["DOCKER_HOST"])
        # DOCKER_CONTEXT takes precedence over DOCKER_HOST for explicit contexts.
        context = os.getenv("DOCKER_CONTEXT") or command(["docker", "context", "show"])
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", context):
            raise ValueError("Invalid context name")
        endpoint = command(
            ["docker", "context", "inspect", context, "--format", "{{.Endpoints.docker.Host}}"]
        )
        cli = local_cli(context, endpoint)
        if (
            os.getenv("DOCKER_HOST")
            and not os.getenv("DOCKER_CONTEXT")
            and os.getenv("DOCKER_HOST") != endpoint
        ):
            raise ValueError("DOCKER_HOST differs from current local context")
        stage = "image"
        image_id = command([*cli, "image", "inspect", "--format", "{{.Id}}", IMAGE])
        cmd = run_command(context, endpoint, image_id)
        report["image_id"] = image_id
        stage = "run"
        raw = command(cmd, timeout=35)
        stage = "validate"
        report["checks"] = parse_replies(raw)
        report["passed"] = True
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        report["failed_at"] = stage
        report["error"] = (
            str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
        )
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    directory = Path(__file__).resolve().parents[1] / "results" / "redis_smoke"
    directory.mkdir(parents=True, exist_ok=True)
    filename = directory / (start.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with filename.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(filename, "PASS" if report["passed"] else "FAILED", report.get("failed_at", ""))
    print(LIMITATION)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
