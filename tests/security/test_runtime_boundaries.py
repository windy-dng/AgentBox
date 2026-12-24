"""Opt-in non-destructive checks. They cannot certify isolation under hostile workloads."""

import asyncio
import os
from uuid import uuid4

import pytest

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.runtime.session_manager import SessionManager

pytestmark = [
    pytest.mark.docker,
    pytest.mark.security,
    pytest.mark.skipif(
        os.getenv("AGENTBOX_RUN_DOCKER") != "1",
        reason="Requires isolated Linux Docker test environment and explicit AGENTBOX_RUN_DOCKER=1",
    ),
]


@pytest.mark.parametrize("policy", ["destroy", "reset"])
def test_container_boundaries(policy: str) -> None:
    async def run() -> None:
        m = SessionManager(
            Settings(
                namespace="test" + uuid4().hex,
                pool_enabled=False,
                release_policy=policy,
                output_cap_bytes=2048,
            )
        )
        await m.start()
        try:
            a = (await m.create("test"))["session_id"]
            container = m.slots[a].container
            await asyncio.to_thread(container.reload)
            cfg = container.attrs["HostConfig"]
            assert cfg["NetworkMode"] == "none"
            assert cfg["Memory"] > 0 and cfg["MemorySwap"] == cfg["Memory"]
            assert cfg["PidsLimit"] > 0 and cfg["NanoCpus"] > 0
            assert cfg["ReadonlyRootfs"] and not cfg["Binds"]
            assert set(cfg["CapDrop"]) == {"ALL"}
            mounts = container.attrs["Mounts"]
            assert all(
                mnt["Type"] == "tmpfs" or mnt["Destination"] == "/workspace" for mnt in mounts
            )
            (workspace,) = [mnt for mnt in mounts if mnt["Destination"] == "/workspace"]
            assert (
                workspace["Type"] == "volume" and workspace["Driver"] == "local" and workspace["RW"]
            )
            volume_name = workspace["Name"]
            vol = await asyncio.to_thread(m.docker.client.volumes.get, volume_name)
            assert vol.attrs["Options"]["type"] == "tmpfs"
            assert vol.attrs["Labels"]["agentbox.workspace"] == a
            probe = """import os, socket
assert os.getuid()==1000 and not os.path.exists('/var/run/docker.sock')
assert not [n for _,n in socket.if_nameindex() if n!='lo']
assert os.statvfs('/').f_flag & os.ST_RDONLY
ws = os.statvfs('/workspace')
assert not ws.f_flag & os.ST_RDONLY
assert ws.f_blocks * ws.f_frsize == EXPECTED_BYTES
assert os.stat('/workspace').st_uid == os.getuid()
with open('/proc/self/mountinfo') as mountinfo:
    assert any(line.split()[4]=='/workspace' and ' - tmpfs ' in line for line in mountinfo)
sentinel=439
print("x"*8192)
"""
            probe = probe.replace("EXPECTED_BYTES", str(m.s.sandbox_disk_mb * 1024**2))
            response = [ev async for ev in m.stream("test", a, probe, 10)]
            assert response[-1]["status"] == "ok" and response[-1]["truncated"]
            assert (
                sum(len(ev["text"].encode()) for ev in response if ev["type"] == "stream") <= 2048
            )
            with pytest.raises(BoxError) as exc:
                await m.download("test", a, "../../etc/passwd")
            assert exc.value.code == "INVALID_PATH"
            await m.upload("test", a, "data/sentinel.csv", b"a,b\n")
            assert await m.download("test", a, "data/sentinel.csv") == b"a,b\n"
            await m.close("test", a)
            from docker.errors import NotFound

            with pytest.raises(NotFound):
                await asyncio.to_thread(m.docker.client.volumes.get, volume_name)
            b = (await m.create("test"))["session_id"]
            assert not await m.list_files("test", b, "data")
            assert "sentinel" not in await m.inspect_vars("test", b)
            await m.close("test", b)
        finally:
            await m.shutdown()

    asyncio.run(run())
