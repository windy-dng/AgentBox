"""Dry checks for the live test launcher. No Docker engine, user data or model calls."""

import struct
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentbox.runtime.exec_bridge import FrameReader
from scripts import verify_local as v

RID = "1" * 32
IMAGE = "sha256:" + "a" * 64


def test_socket_timeout_read_path():
    class NamedPipe:
        data = struct.pack(">BxxxI", 1, 3) + b"{}\n"

        def settimeout(self, seconds):
            assert 0 < seconds <= 2

        def recv_into(self, target):
            n = min(2, len(self.data), len(target))
            target[:n] = self.data[:n]
            self.data = self.data[n:]
            return n

        def recv(self, _):
            pytest.fail("NpipeSocket.recv lacks the configured timeout")

    assert FrameReader(NamedPipe(), 32).line(time.monotonic() + 2) == b"{}"


def test_only_local_preflight():
    pytest.importorskip("docker")
    from docker.errors import ImageNotFound

    engine = Mock()
    engine.version.return_value = {"Os": "linux"}
    engine.images.get.side_effect = [
        SimpleNamespace(id=IMAGE),
        SimpleNamespace(id=IMAGE),
        ImageNotFound("missing"),
    ]
    assert v.inspect_local(engine) == {v.REDIS: IMAGE, v.SANDBOX: IMAGE, v.RUNTIME: None}
    assert not engine.containers.mock_calls and not engine.images.pull.called
    engine.version.return_value = {"Os": "windows"}
    with pytest.raises(RuntimeError):
        v.inspect_local(engine)


def test_restricted_redis_and_child_environment(monkeypatch):
    options = v.redis_options(IMAGE, RID)
    assert options["ports"] == {"6379/tcp": ("127.0.0.1", None)}
    assert not options.get("volumes") and not options.get("privileged")
    assert options["image"] == IMAGE and options["read_only"] and options["cap_drop"] == ["ALL"]
    with pytest.raises(ValueError):
        v.redis_options("redis:7-alpine", RID)
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid")
    monkeypatch.setenv("AGENTBOX_TEST_REDIS_URL", "redis://example.invalid")
    env = v.child_env(RID, IMAGE)
    assert {
        "DOCKER_HOST",
        "AGENTBOX_TEST_REDIS_URL",
        "LLM_API_KEY",
        "AGENTBOX_API_KEYS",
    }.isdisjoint(env)
    assert env["SANDBOX_IMAGE"] == IMAGE and env["AGENTBOX_VERIFY_RUN"] == RID


def test_cleanup_never_targets_untagged_or_unrelated_containers():
    engine = Mock()
    peers = [
        Mock(labels=labels)
        for labels in [
            {},
            {v.LABEL: "other", "agentbox.test-role": "redis"},
            {v.LABEL: RID},
            {v.LABEL: RID, "agentbox.test-role": "redis"},
            {v.LABEL: RID, "agentbox.managed": "true", "agentbox.template": "python-ds"},
        ]
    ]
    engine.containers.list.return_value = peers
    v.cleanup(engine, RID)
    engine.containers.list.assert_called_once_with(
        all=True, filters={"label": [f"agentbox.verify={RID}"]}
    )
    for c in peers[:3]:
        c.remove.assert_not_called()
    for c in peers[3:]:
        c.remove.assert_called_once_with(force=True, v=True)
    with pytest.raises(ValueError):
        v.cleanup(engine, "")


def test_missing_images_no_container_or_tests(tmp_path, monkeypatch):
    engine = Mock()
    monkeypatch.setattr(v, "run_group", lambda *args: pytest.fail("must stay idle"))
    info = dict(run_id=RID, images={v.REDIS: None, v.SANDBOX: None, v.RUNTIME: None}, groups={})
    assert not v.run_checks(engine, info, tmp_path)
    assert not engine.mock_calls
    assert all(row["status"] == "blocked" for row in info["groups"].values())


@pytest.mark.parametrize(
    "xml,code,expected",
    [
        ("<testcase/>", 0, "passed"),
        ("<testcase><skipped/></testcase>", 0, "failed"),
        ("<testcase><failure/></testcase>", 1, "failed"),
        ("", 0, "failed"),
    ],
)
def test_real_group_requires_actual_pass(tmp_path, monkeypatch, xml, code, expected):
    def run(command, **kwargs):
        assert kwargs["timeout"] > 0 and "pytest" in command
        (tmp_path / "group.xml").write_text(f"<testsuite>{xml}</testsuite>", encoding="utf8")
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(v.subprocess, "run", run)
    assert v.run_group(tmp_path, "group", "docker", {})["status"] == expected
