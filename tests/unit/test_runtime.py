import asyncio
import io
import struct
import tarfile
import time

import pytest

from agentbox.config import Settings
from agentbox.errors import BoxError
from agentbox.runtime.exec_bridge import FrameReader
from agentbox.runtime.sandbox import container_options, normalize_path, pack_file, unpack_file
from agentbox.runtime.session_manager import Session, SessionManager


def test_safe_container_spec() -> None:
    config = Settings(pool_enabled=False)
    cfg = container_options(config, "fixture")
    assert cfg["network_mode"] == "none" and cfg["read_only"]
    assert cfg["cap_drop"] == ["ALL"] and cfg["user"] == "1000:1000"
    assert "no-new-privileges" in cfg["security_opt"]
    assert cfg["mem_limit"] == cfg["memswap_limit"] == config.sandbox_mem_mb * 2**20
    assert not cfg.get("volumes") and not cfg.get("privileged") and not cfg.get("ports")
    assert set(cfg["tmpfs"]) == {"/tmp", "/run/agentbox"}
    (workspace,) = cfg["mounts"]
    assert workspace["Target"] == "/workspace" and workspace["Type"] == "volume"
    assert workspace["Source"] == "" and workspace["ReadOnly"] is False
    options = workspace["VolumeOptions"]
    assert options["NoCopy"] and options["Labels"]["agentbox.workspace"] == "fixture"
    assert options["DriverConfig"]["Name"] == "local"
    driver = options["DriverConfig"]["Options"]
    assert driver["device"] == driver["type"] == "tmpfs"
    assert set(driver["o"].split(",")) == {
        f"size={config.sandbox_disk_mb}m",
        "uid=1000",
        "gid=1000",
        "mode=0700",
        "nosuid",
        "nodev",
    }
    assert 0 < cfg["pids_limit"] and cfg["nano_cpus"] > 0
    assert not {"LLM_API_KEY", "AGENTBOX_API_KEYS"} & set(cfg["environment"])


@pytest.mark.parametrize(
    "path",
    [
        "/workspace/file",
        "C:/x",
        "data/../x",
        "x//y",
        r"data\file",
        "abc\x00",
        "../../etc/passwd",
        "a/.hidden",
        "a/.",
        "",
        "x/",
        "a" * 256,
    ],
)
def test_paths_fail_closed(path: str) -> None:
    with pytest.raises(BoxError, match="path"):
        normalize_path(path)


def test_safe_paths() -> None:
    assert normalize_path("data/测试.xlsx") == "data/测试.xlsx"
    assert normalize_path("", directory=True) == "."
    assert normalize_path(".", directory=True) == "."


def test_transfer_roundtrip_and_cap() -> None:
    payload = b"data,\x00"
    raw = pack_file("stage", payload)
    assert unpack_file("stage", [raw[:13], raw[13:]], len(payload)) == payload
    with pytest.raises(BoxError):
        unpack_file("other", [raw], len(payload))
    with pytest.raises(BoxError):
        unpack_file("stage", [raw], len(payload) - 1)


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE])
def test_no_links_or_dirs(kind: bytes) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        info = tarfile.TarInfo("stage")
        info.type = kind
        info.linkname = "../other"
        archive.addfile(info)
    with pytest.raises(BoxError):
        unpack_file("stage", [buf.getvalue()], 128)


class Fragments(io.BytesIO):
    def recv(self, n: int) -> bytes:
        return self.read(min(n, 3))

    def settimeout(self, n: float) -> None:
        assert n > 0


def frame(data: bytes, channel: int = 1) -> bytes:
    return struct.pack(">BxxxI", channel, len(data)) + data


def test_reader_split_frames_and_lines() -> None:
    msg = frame(b'{"x"') + frame(b"logs", 2) + frame(b":1}\n{}\n")
    r = FrameReader(Fragments(msg), 64)
    assert r.line(time.monotonic() + 1) == b'{"x":1}'
    assert r.line(time.monotonic() + 1) == b"{}"
    with pytest.raises(EOFError):
        r.line(time.monotonic() + 1)
    with pytest.raises(ValueError):
        FrameReader(Fragments(frame(b"abcd")), 2).line(time.monotonic() + 1)
    with pytest.raises(TimeoutError):
        FrameReader(Fragments(msg), 64).line(time.monotonic() - 1)


def test_no_docker_fallback_and_saturation() -> None:
    async def run() -> None:
        manager = SessionManager(
            Settings(pool_enabled=False, pool_max_total=1, acquire_timeout_s=0.01)
        )
        assert not await manager.ready()
        with pytest.raises(BoxError) as error:
            await manager.create("a")
        assert error.value.status == 503
        manager.pool.total = 1
        with pytest.raises(BoxError) as error:
            await manager.pool.acquire()
        assert error.value.status == 429
        manager.entries["s"] = Session(
            id="s",
            tenant="a",
            template="python-ds",
            container_id="hidden",
            status="busy",
            created_at=0,
            last_active_at=0,
            idle_ttl_s=1,
            generation=1,
            acquire_source="cold",
        )
        assert "container_id" not in await manager.get("a", "s")
        with pytest.raises(BoxError) as error:
            await manager.get("b", "s")
        assert error.value.status == 404
        with pytest.raises(BoxError) as error:
            await manager.close("a", "s")
        assert error.value.code == "SESSION_BUSY"
        with pytest.raises(BoxError) as error:
            await anext(manager.stream("a", "s", "pass", 1))
        assert error.value.status == 409
        with pytest.raises(BoxError) as error:
            await anext(manager.stream("a", "s", "pass", float("nan")))
        assert error.value.code == "INVALID_TIMEOUT"

    asyncio.run(run())


def test_engine_payload_uses_private_tmpfs_volume_without_host_path():
    """Exercise the actual installed Docker SDK serializer, without opening the engine."""
    pytest.importorskip("docker")
    from docker.models.containers import _create_container_args

    opts = container_options(Settings(sandbox_disk_mb=137), "test-session")
    args = _create_container_args({"version": "1.54", **opts})
    host = args["host_config"]
    assert host["ReadonlyRootfs"] and host["NetworkMode"] == "none"
    assert not host.get("Binds") and not host.get("Privileged")
    assert "/workspace" not in host["Tmpfs"]
    (mnt,) = host["Mounts"]
    assert mnt["Type"] == "volume" and not mnt["Source"] and mnt["Target"] == "/workspace"
    assert mnt["VolumeOptions"]["DriverConfig"]["Options"] == {
        "type": "tmpfs",
        "device": "tmpfs",
        "o": "size=137m,uid=1000,gid=1000,mode=0700,nosuid,nodev",
    }


def test_upload_cleanup_uses_root_after_invalid_parent():
    from unittest.mock import Mock

    from agentbox.runtime.sandbox import transfer

    c = Mock()
    c.put_archive.return_value = True
    c.exec_run.side_effect = [
        Mock(exit_code=0, output=b'{"error":"invalid_path"}'),
        Mock(exit_code=0, output=b"{}"),
    ]
    with pytest.raises(BoxError) as err:
        transfer(c, "put", "data/link/value.csv", 20, b"x\n2\n")
    assert err.value.code == "INVALID_PATH"
    put, clear = [call.args[0] for call in c.exec_run.call_args_list]
    assert put[3:5] == ["put", "data/link/value.csv"]
    assert clear[3:5] == ["clear", "."]
    assert put[5] == clear[5] and put[5].startswith(".transfer_")
    root, raw = c.put_archive.call_args.args
    assert root == "/workspace" and unpack_file(put[5], [raw], 20) == b"x\n2\n"


def test_reject_inconsistent_download_size():
    from unittest.mock import Mock

    from agentbox.runtime.sandbox import transfer

    c = Mock()
    c.exec_run.side_effect = [
        Mock(exit_code=0, output=b'{"size":4}'),
        Mock(exit_code=0, output=b"{}"),
    ]
    c.get_archive.side_effect = lambda path: ([pack_file(path.split("/")[-1], b"123")], {})
    with pytest.raises(BoxError) as err:
        transfer(c, "get", "data/input.csv", 20)
    assert err.value.code == "TRANSFER_FAILED"
    assert c.exec_run.call_args.args[0][3:5] == ["clear", "."]
