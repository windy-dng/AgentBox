"""Immutable sandbox defaults and bounded Docker archive transfer."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

from agentbox.config import Settings
from agentbox.errors import BoxError

TEMPLATE = "python-ds"
ROOT = "/workspace"


def container_options(s: Settings, sid: str) -> dict[str, Any]:
    # An ordinary HostConfig.Tmpfs has a different filesystem view in the
    # daemon's archive API. A private anonymous local-driver volume backed by
    # tmpfs is a writable mount visible to both views. No host bind or reuse.
    workspace = {
        "Type": "volume",
        "Source": "",
        "Target": ROOT,
        "ReadOnly": False,
        "VolumeOptions": {
            "NoCopy": True,
            "Labels": {"agentbox.workspace": sid, "agentbox.namespace": s.namespace},
            "DriverConfig": {
                "Name": "local",
                "Options": {
                    "type": "tmpfs",
                    "device": "tmpfs",
                    "o": f"size={s.sandbox_disk_mb}m,uid=1000,gid=1000,mode=0700,nosuid,nodev",
                },
            },
        },
    }
    memory = s.sandbox_mem_mb * 1024**2
    return dict(
        image=s.sandbox_image,
        network_mode="none",
        user="1000:1000",
        read_only=True,
        cap_drop=["ALL"],
        security_opt=["no-new-privileges"],
        mem_limit=memory,
        memswap_limit=memory,
        pids_limit=s.sandbox_pids_limit,
        nano_cpus=round(s.sandbox_cpus * 1e9),
        mounts=[workspace],
        tmpfs={
            "/tmp": "size=64m,mode=1777,nosuid,nodev",
            "/run/agentbox": "size=1m,uid=1000,gid=1000,mode=0700,nosuid,nodev",
        },
        labels={
            "agentbox.managed": "true",
            "agentbox.namespace": s.namespace,
            "agentbox.template": TEMPLATE,
            "agentbox.session_id": sid,
        },
        environment={
            "OUTPUT_CAP_BYTES": str(s.output_cap_bytes),
            "INTERRUPT_GRACE_S": str(s.interrupt_grace_s),
        },
    )


def normalize_path(path: str, *, directory: bool = False) -> str:
    if directory and path in ("", "."):
        return "."
    if not path or len(path.encode()) > 1024 or any(ord(c) < 32 or c in ":\\\x7f" for c in path):
        raise BoxError("INVALID_PATH", "Invalid workspace path")
    if any(
        not part or part.startswith(".") or len(part.encode()) > 255 for part in path.split("/")
    ):
        raise BoxError("INVALID_PATH", "Expected a relative path below /workspace")
    return str(PurePosixPath(path))


def pack_file(stage: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        entry = tarfile.TarInfo(stage)
        entry.uid = entry.gid = 1000
        entry.mode = 0o600
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
    return buf.getvalue()


def unpack_file(stage: str, chunks: Any, limit: int) -> bytes:
    buf = io.BytesIO()
    for chunk in chunks:
        if buf.tell() + len(chunk) > limit + 65536:
            raise BoxError("FILE_TOO_LARGE", "File exceeds byte limit", 413)
        buf.write(chunk)
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:") as tar:
        entry = tar.next()
        if (
            not entry
            or entry.name != stage
            or not entry.isreg()
            or entry.size < 0
            or entry.size > limit
        ):
            raise BoxError("INVALID_PATH", "Unexpected archive member")
        handle = tar.extractfile(entry)
        if not handle:
            raise BoxError("INVALID_PATH", "Empty archive")
        data = handle.read(limit + 1)
        if len(data) != entry.size or tar.next() is not None:
            raise BoxError("INVALID_PATH", "Unexpected archive payload")
        return data


def transfer(container: Any, op: str, path: str, limit: int, data: bytes = b"") -> Any:
    path = normalize_path(path, directory=op == "list")
    if len(data) > limit:
        raise BoxError("FILE_TOO_LARGE", "File exceeds byte limit", 413)
    stage = ".transfer_" + uuid4().hex

    def run(command: str) -> dict[str, Any]:
        proc = container.exec_run(
            # The broker traverses the supplied parent even for clear. Always
            # clear at the workspace root, including after an invalid target.
            [
                "python",
                "-I",
                "/opt/agentbox/files.py",
                command,
                "." if command == "clear" else path,
                stage,
                str(limit),
            ],
            user="1000:1000",
        )
        if proc.exit_code != 0:
            raise BoxError("INVALID_PATH", "File broker failed")
        event = json.loads(proc.output)
        match event.get("error"):
            case "not_found":
                raise BoxError("NOT_FOUND", "Workspace file missing", 404)
            case "too_large":
                raise BoxError("FILE_TOO_LARGE", "File exceeds byte limit", 413)
            case "invalid_path":
                raise BoxError("INVALID_PATH", "Only regular workspace files are allowed")
        return event

    if op == "list":
        return run("list")["files"]
    try:
        if op == "put":
            if not container.put_archive(ROOT, pack_file(stage, data)):
                raise BoxError("INTERNAL", "Upload failed", 500)
            run("put")
            return {"path": path, "size": len(data)}
        if op == "get":
            expected = run("get")["size"]
            chunks, _ = container.get_archive(f"{ROOT}/{stage}")
            content = unpack_file(stage, chunks, limit)
            if len(content) != expected:
                raise BoxError("TRANSFER_FAILED", "Workspace file size mismatch", 502)
            return content
        raise ValueError("unknown transfer operation")
    finally:
        run("clear")
