"""Run an existing Ollama executable on a dedicated loopback port. No downloads."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import AsyncIterator, Iterator

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentbox.agent.ollama import LOCAL_MODEL, LocalOllama  # noqa: E402


def installed() -> tuple[str, Path, str]:
    exe = shutil.which("ollama")
    if not exe:
        raise RuntimeError("Ollama executable not found")
    home = Path.home() / ".ollama"
    if not (home / "id_ed25519").is_file() or not (home / "id_ed25519").stat().st_size:
        raise RuntimeError("Existing Ollama identity required. Automatic key creation disabled.")
    models = home / "models"
    file = models / "manifests/registry.ollama.ai/library" / LOCAL_MODEL.replace(":", "/")
    raw = file.read_bytes()
    meta = json.loads(raw)
    for item in [meta["config"], *meta["layers"]]:
        blob = models / "blobs" / item["digest"].replace(":", "-")
        if not blob.is_file() or blob.stat().st_size != item["size"]:
            raise RuntimeError("Incomplete Ollama model files")
    return exe, models, hashlib.sha256(raw).hexdigest()


@contextmanager
def inference_directory(temp: Path) -> Iterator[str]:
    """Only clean the directory owned by this process, preserving an in-flight error."""
    scratch = tempfile.TemporaryDirectory(dir=temp, prefix="inference-")
    try:
        yield scratch.name
    finally:
        active = sys.exc_info()[0] is not None
        for delay in (0, 0.2, 0.5, 1, 2, 4):
            if delay:
                time.sleep(delay)
            try:
                scratch.cleanup()
                break
            except PermissionError:
                if delay == 4:
                    if not active:
                        raise
                    print("Temporary directory still busy after shutdown", file=sys.stderr)


@asynccontextmanager
async def local_model() -> AsyncIterator[tuple[LocalOllama, dict]]:
    exe, models, expected = installed()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host = "127.0.0.1:" + str(sock.getsockname()[1])
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATH",
            "PATHEXT",
            "USERPROFILE",
            "HOME",
            "APPDATA",
            "LOCALAPPDATA",
            "PROGRAMDATA",
            "HOMEDRIVE",
            "HOMEPATH",
            "SYSTEMDRIVE",
            "LD_LIBRARY_PATH",
        }
    }
    temp = ROOT / ".tmp"
    temp.mkdir(exist_ok=True)
    with inference_directory(temp) as work:
        env.update(
            OLLAMA_HOST=host,
            OLLAMA_MODELS=str(models),
            OLLAMA_NOPRUNE="1",
            OLLAMA_NO_CLOUD="1",
            OLLAMA_NUM_PARALLEL="1",
            TEMP=work,
            TMP=work,
            TMPDIR=work,
        )
        client = LocalOllama("http://" + host)
        proc = subprocess.Popen(
            [exe, "serve"],
            env=env,
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            async with asyncio.timeout(35):
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError("Local Ollama failed to start")
                    try:
                        meta = await client.identity()
                        break
                    except httpx.ConnectError:
                        await asyncio.sleep(0.35)
            if meta["digest"] != expected or proc.poll() is not None:
                raise RuntimeError("Local service and on-disk weights do not match")
            yield client, meta
        finally:
            await client.aclose()
            if proc.poll() is None:
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    await asyncio.to_thread(proc.wait, timeout=5)
            await asyncio.sleep(0.6)
