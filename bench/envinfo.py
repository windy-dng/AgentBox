"""Inspect only the local engine and restrict the recorded metadata to a non-secret allowlist."""

import os
import platform
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SAFE_KEYS = (
    "SANDBOX_IMAGE",
    "SANDBOX_MEM_MB",
    "SANDBOX_CPUS",
    "SANDBOX_DISK_MB",
    "SANDBOX_PIDS_LIMIT",
    "POOL_ENABLED",
    "POOL_TARGET_SIZE",
    "POOL_MAX_TOTAL",
    "ADMISSION_ENABLED",
    "MAX_QUEUE_DEPTH",
    "RATE_LIMIT_RPS",
    "RATE_LIMIT_BURST",
    "CLAIM_IDLE_MS",
    "MAX_SESSIONS_PER_TENANT",
    "RELEASE_POLICY",
    "AGENTBOX_SCRIPTED",
)


def git_sha() -> str | None:
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def local_port(url: str) -> int:
    u = urlsplit(url)
    if (
        u.scheme != "http"
        or u.hostname != "127.0.0.1"
        or u.port is None
        or u.path not in {"", "/"}
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
    ):
        raise ValueError("Only http://127.0.0.1:PORT endpoints are accepted")
    return u.port


def public_config(entries: list[str]) -> dict[str, str]:
    return {k: v for item in entries for k, _, v in [item.partition("=")] if k in SAFE_KEYS}


def enabled(value: str) -> bool:
    return value.lower() in {"1", "true", "yes", "on"}


def docker_local() -> Any:
    import docker

    url = "npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock"
    return docker.DockerClient(base_url=url, timeout=20)


def services(engine: Any, service: str) -> list:
    if service not in {"worker", "runtime"}:
        raise ValueError("Invalid service")
    return engine.containers.list(
        filters={
            "label": [
                "com.docker.compose.project=agentbox",
                f"com.docker.compose.service={service}",
            ]
        }
    )


def environment(engine: Any, url: str, require_scripted: bool) -> tuple[dict, Any, list]:
    port = local_port(url)
    runtimes = services(engine, "runtime")
    if len(runtimes) != 1:
        raise ValueError("Expected one running agentbox runtime")
    runtime = runtimes[0]
    runtime.reload()
    published = runtime.attrs["NetworkSettings"]["Ports"].get("8000/tcp") or []
    if not any(x["HostIp"] == "127.0.0.1" and int(x["HostPort"]) == port for x in published):
        raise ValueError("Port not published on loopback by agentbox runtime")
    workers = services(engine, "worker")
    if require_scripted and not workers:
        raise ValueError("Dedicated scripted worker required")
    for worker in workers:
        worker.reload()
        cfg = public_config(worker.attrs["Config"]["Env"])
        if require_scripted and not enabled(cfg.get("AGENTBOX_SCRIPTED", "")):
            raise ValueError("All worker replicas must have AGENTBOX_SCRIPTED=true")
    info = engine.info()
    return (
        dict(
            cpu=platform.processor() or None,
            host_cpu_count=os.cpu_count(),
            os=platform.platform(),
            engine_cpu_count=info.get("NCPU"),
            engine_memory_bytes=info.get("MemTotal"),
            docker=info.get("ServerVersion"),
            git_sha=git_sha(),
            workers=len(workers),
            config=public_config(runtime.attrs["Config"]["Env"]),
        ),
        runtime,
        workers,
    )
