from __future__ import annotations

import asyncio
import os
import re
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from agentbox.config import Settings
from agentbox.errors import BoxError

from .exec_bridge import ExecBridge
from .sandbox import container_options


@dataclass
class Slot:
    id: str
    container: Any
    bridge: ExecBridge
    generation: int

    async def destroy(self) -> None:
        self.bridge.close()
        try:
            await asyncio.to_thread(self.container.remove, force=True, v=True)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise


def local_endpoint() -> str:
    """Use the local Linux engine only, never DOCKER_HOST or a remote context."""
    if os.name == "nt":
        return "npipe:////./pipe/dockerDesktopLinuxEngine"
    return "unix:///var/run/docker.sock"


class DockerClient:
    """Local Linux Docker Engine, including Docker Desktop on Windows."""

    def __init__(self, s: Settings):
        self.s = s
        self.client: Any = None

    def open(self) -> None:
        try:
            import docker
        except ImportError as exc:
            raise BoxError("RUNTIME_UNAVAILABLE", "Docker SDK is missing", 503) from exc
        self.client = docker.DockerClient(base_url=local_endpoint(), timeout=20)
        if not self.client.ping():
            raise RuntimeError("Docker unavailable")
        image = self.client.images.get(self.s.sandbox_image)
        if image.attrs.get("Config", {}).get("Volumes"):
            raise RuntimeError("Sandbox images may not declare volumes")
        self.image = image.id

    async def attach(self, container: Any, sid: str) -> Slot:
        bridge = ExecBridge(container, self.s.output_cap_bytes)
        try:
            event = await bridge.command("ping")
            if not event.get("ready"):
                raise RuntimeError("kernel not ready")
            return Slot(sid, container, bridge, int(event["generation"]))
        except BaseException:
            bridge.close()
            raise

    async def create(self) -> Slot:
        sid = uuid4().hex
        options = container_options(self.s, sid)
        options["image"] = self.image
        run_id = os.getenv("AGENTBOX_VERIFY_RUN", "")
        if run_id and re.fullmatch("[0-9a-f]{32}", run_id):
            options["labels"]["agentbox.verify"] = run_id
        # create(), unlike run(), never pulls a missing image.
        container = await asyncio.to_thread(self.client.containers.create, **options)
        try:
            await asyncio.to_thread(container.start)
            return await self.attach(container, sid)
        except BaseException:
            with suppress(Exception):
                await asyncio.to_thread(container.remove, force=True, v=True)
            raise

    def list_owned(self) -> list[Any]:
        return self.client.containers.list(
            all=True,
            filters={"label": ["agentbox.managed=true", f"agentbox.namespace={self.s.namespace}"]},
        )
