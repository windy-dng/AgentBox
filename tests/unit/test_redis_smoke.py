"""Pure assembly and parser checks only. No docker context, daemon or Redis access."""

import json

import pytest

from scripts.redis_smoke import ensure_local, parse_replies, run_command

IMAGE_ID = "sha256:" + "1" * 64


@pytest.mark.parametrize(
    "endpoint",
    [
        "npipe:////./pipe/docker_engine",
        "npipe:////./pipe/dockerDesktopLinuxEngine",
        "unix:///var/run/docker.sock",
    ],
)
def test_isolated_command(endpoint: str) -> None:
    args = run_command("desktop-linux", endpoint, IMAGE_ID)
    assert args[:4] == ["docker", "--host", endpoint, "run"]
    assert {
        "--rm",
        "--network=none",
        "--pull=never",
        "--user=redis",
        "--read-only",
        "--cap-drop=ALL",
    } <= set(args)
    assert not any(
        s.startswith(("--publish", "--volume", "--mount", "--privileged", "-p", "-v", "--env"))
        for s in args
    )
    assert args[-4] == IMAGE_ID
    assert all(
        name in args[-1] for name in ["XGROUP", "XADD", "XREADGROUP", "XAUTOCLAIM", "XACK", "NX EX"]
    )


@pytest.mark.parametrize(
    "endpoint",
    [
        "tcp://127.0.0.1:2375",
        "ssh://foo",
        "npipe:////remote/pipe/docker_engine",
        "unix:////remote/socket",
        "unix:///run/../docker.sock",
        "",
    ],
)
def test_remote_or_ambiguous_context_is_rejected(endpoint: str) -> None:
    with pytest.raises(ValueError):
        ensure_local(endpoint)


def test_requires_local_image_id() -> None:
    with pytest.raises(ValueError):
        run_command("default", "unix:///var/run/docker.sock", "redis:7-alpine")


def test_redis_protocol_fixture() -> None:
    entries = [["1-0", ["task_id", "sample"]]]
    fixture = [
        "OK",
        "1-0",
        [["tasks:interactive", entries]],
        ["0-0", entries, []],
        1,
        0,
        "OK",
        None,
        "first",
        86400,
    ]
    raw = "\n".join(json.dumps(item) for item in fixture)
    assert parse_replies(raw)["set_duplicate"] is None
    for index, val in enumerate([None, "9-0", [], ["0-0", [], []], 0, 1, None, "OK", "second", -1]):
        changed = fixture.copy()
        changed[index] = val
        with pytest.raises(ValueError):
            parse_replies("\n".join(json.dumps(item) for item in changed))
    for malformed in [raw + "\nextra", raw.replace('"OK"', "OK"), ""]:
        with pytest.raises(ValueError):
            parse_replies(malformed)
