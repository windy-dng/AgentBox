"""Verify preinstalled images on a local Docker Desktop / Linux engine.

Default is read-only Docker inspection. --run-local creates disposable test
containers only. No pull, build, Compose, business container or real LLM access.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentbox.runtime.docker_client import local_endpoint  # noqa: E402

REDIS = "redis:7-alpine"
SANDBOX = "agentbox-sandbox:latest"
RUNTIME = "agentbox-runtime:local"
LABEL = "agentbox.verify"


def inspect_local(client) -> dict:
    from docker.errors import ImageNotFound

    if client.version().get("Os") != "linux":
        raise RuntimeError("Linux Docker engine required")
    images = {}
    for name in [REDIS, SANDBOX, RUNTIME]:
        try:
            image = client.images.get(name)
        except ImageNotFound:
            images[name] = None
            continue
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image.id):
            raise RuntimeError("Invalid local image identifier")
        images[name] = image.id
    return images


def redis_options(image_id, run_id):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("Redis must use an inspected image ID")
    return dict(
        image=image_id,
        labels={LABEL: run_id, "agentbox.test-role": "redis"},
        entrypoint=["redis-server"],
        command=[
            "--bind",
            "0.0.0.0",
            "--port",
            "6379",
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            "/data",
            "--loglevel",
            "warning",
        ],
        user="redis",
        read_only=True,
        cap_drop=["ALL"],
        security_opt=["no-new-privileges"],
        pids_limit=32,
        mem_limit="128m",
        memswap_limit="128m",
        nano_cpus=500_000_000,
        ports={"6379/tcp": ("127.0.0.1", None)},
        tmpfs={"/data": "rw,nosuid,nodev,noexec,size=8m,mode=1777"},
    )


def start_redis(client, image_id, run_id):
    from redis import Redis
    from redis.exceptions import ConnectionError, TimeoutError

    # create never pulls; only this new instance gets a loopback ephemeral port.
    box = client.containers.create(**redis_options(image_id, run_id))
    box.start()
    box.reload()
    bindings = box.attrs["NetworkSettings"]["Ports"].get("6379/tcp") or []
    if len(bindings) != 1 or bindings[0]["HostIp"] != "127.0.0.1":
        raise RuntimeError("Expected a single loopback binding")
    port = int(bindings[0]["HostPort"])
    if not 0 < port <= 65535:
        raise RuntimeError("Invalid host port")
    url = f"redis://127.0.0.1:{port}/0"
    with Redis.from_url(url, socket_connect_timeout=1, socket_timeout=2) as connection:
        for _ in range(20):
            try:
                if connection.ping():
                    version = connection.info("server")["redis_version"]
                    if not version.startswith("7."):
                        raise RuntimeError("Redis 7 required")
                    return url, version
            except (ConnectionError, TimeoutError):
                time.sleep(0.2)
    raise RuntimeError("Disposable Redis was not ready")


def child_env(run_id, image_id=None, url=None):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "USERPROFILE",
            "HOMEDRIVE",
            "HOMEPATH",
            "HOME",
            "LOCALAPPDATA",
            "APPDATA",
            "PROGRAMDATA",
            "SYSTEMDRIVE",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
        }
    }
    tmp = ROOT / ".tmp"
    tmp.mkdir(exist_ok=True)
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        TMP=str(tmp),
        TEMP=str(tmp),
        TMPDIR=str(tmp),
        AGENTBOX_VERIFY_RUN=run_id,
        POOL_ENABLED="false",
    )
    if image_id:
        env.update(AGENTBOX_RUN_DOCKER="1", SANDBOX_IMAGE=image_id)
    if url:
        env["AGENTBOX_TEST_REDIS_URL"] = url
    return env


def run_group(folder, name, marker, env):
    xml = folder / (name + ".xml")
    log = folder / (name + ".txt")
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        # Autoload is disabled for this child. Load only the declared async
        # plugin so pytest understands the project's fixture-loop setting.
        "-p",
        "pytest_asyncio.plugin",
        "-q",
        "-rs",
        "--tb=short",
        "tests/integration",
        "tests/security",
        "-m",
        marker,
        "--junitxml=" + str(xml),
    ]
    print(f"Running {name}", flush=True)
    with log.open("xb") as output:
        try:
            rc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=420,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "log": log.name}
    cases = ET.parse(xml).findall(".//testcase") if xml.exists() else []
    counts = {k: sum(c.find(k) is not None for c in cases) for k in ("failure", "error", "skipped")}
    passed = len(cases) - sum(counts.values())
    return {
        "status": "passed" if rc == 0 and passed > 0 and not any(counts.values()) else "failed",
        "passed": passed,
        **counts,
        "exit_code": rc,
        "log": log.name,
    }


def cleanup(client, run_id):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid verification ID")
    # Exact random label plus a second role check, no enumeration of other projects.
    failures = []
    selection = {"label": [f"{LABEL}={run_id}"]}
    for c in client.containers.list(all=True, filters=selection):
        tags = c.labels
        if tags.get(LABEL) != run_id or not (
            tags.get("agentbox.test-role") == "redis"
            or (
                tags.get("agentbox.managed") == "true"
                and tags.get("agentbox.template") == "python-ds"
            )
        ):
            continue
        try:
            c.remove(force=True, v=True)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                failures.append(c.short_id)
    if failures:
        raise RuntimeError("Test container cleanup failed: " + ",".join(failures))


def explain(exc):
    msg = str(exc)
    if "拒绝访问" in msg or "permission denied" in msg.lower() or "(5, 'CreateFile'" in msg:
        return "Docker pipe access denied (Windows error 5 or permission denied)"
    if isinstance(exc, ModuleNotFoundError):
        return "Missing Python module: " + str(exc.name)
    if type(exc) is RuntimeError:
        return msg[:220]
    return type(exc).__name__


def run_checks(client, info, output):
    run_id = info["run_id"]
    images = info["images"]
    groups = info["groups"]
    url = None
    if images[REDIS]:
        try:
            url, info["redis_version"] = start_redis(client, images[REDIS], run_id)
            groups["redis"] = run_group(
                output, "redis", "redis and not docker", child_env(run_id, url=url)
            )
        except Exception as exc:
            groups["redis"] = {"status": "blocked", "error": explain(exc)}
    else:
        groups["redis"] = {"status": "blocked", "error": "Missing " + REDIS}
    image = images[SANDBOX]
    if image:
        groups["sandbox"] = run_group(
            output, "sandbox", "docker and not redis", child_env(run_id, image)
        )
    else:
        groups["sandbox"] = {"status": "blocked", "error": "Missing " + SANDBOX}
    if image and url:
        groups["combined"] = run_group(
            output, "combined", "docker and redis", child_env(run_id, image, url)
        )
    else:
        groups["combined"] = {"status": "blocked", "error": "Needs both services"}
    return all(g["status"] == "passed" for g in groups.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-local", action="store_true", help="Run against fresh disposable containers"
    )
    args = p.parse_args()
    now = datetime.now(timezone.utc)
    out = ROOT / "results" / "docker-local" / now.strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    info = dict(
        run_id=uuid4().hex,
        started_at=now.isoformat(),
        endpoint=local_endpoint(),
        mode="integration" if args.run_local else "inspect",
        status="blocked",
        groups={},
        cleanup="not_needed",
        model_calls=0,
    )
    client = None
    started = False
    print("Report:", out, flush=True)
    try:
        import docker

        client = docker.DockerClient(base_url=local_endpoint(), timeout=12)
        info["images"] = inspect_local(client)
        print(json.dumps(info["images"]), flush=True)
        info["status"] = "inspected"
        if args.run_local:
            started = True
            info["status"] = "passed" if run_checks(client, info, out) else "incomplete"
    except Exception as exc:
        info.update(status="blocked", error=explain(exc))
    finally:
        if started:
            try:
                cleanup(client, info["run_id"])
                info["cleanup"] = "completed"
            except Exception as exc:
                info.update(status="incomplete", cleanup=explain(exc))
        if client is not None:
            client.close()
        info["finished_at"] = datetime.now(timezone.utc).isoformat()
        (out / "report.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0 if info["status"] in ("passed", "inspected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
