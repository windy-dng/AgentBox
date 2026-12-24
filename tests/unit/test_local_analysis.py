"""Verify that the local client is opt-in and uploads are bounded before parsing."""

import asyncio
import json
import sys

import httpx
import pytest

from agentbox import analyze
from agentbox.api.app import create_app
from agentbox.api.schemas import Job
from agentbox.config import Settings
from agentbox.errors import BoxError


def test_dry_run_without_model(tmp_path, monkeypatch, capsys):
    (tmp_path / "test.csv").write_bytes(b"n\n3\n7\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze", "--directory", str(tmp_path), "--files", "test.csv", "--question", "sum"],
    )
    monkeypatch.setattr(analyze, "analyze", lambda *args: pytest.fail("Unexpected network call"))
    analyze.main()
    assert json.loads(capsys.readouterr().out) == {
        "mode": "input_check_only",
        "files": 1,
        "bytes": 6,
        "model_calls": 0,
    }


def test_local_checks(tmp_path):
    job = Job(question="sum", files=["first.csv", "second.csv"])
    (tmp_path / "first.csv").write_bytes(b"n\n3\n")
    (tmp_path / "second.csv").write_bytes(b"n\n7\n")
    with pytest.raises(BoxError) as exc:
        analyze.prepare(tmp_path, job, 7)
    assert exc.value.status == 413
    assert len(analyze.prepare(tmp_path, job, 8)) == 2
    for path in ("../bad.csv", "child/book.xlsx", "book.xlsx", "test.xls"):
        (tmp_path / "book.xlsx").write_bytes(b"bad")
        with pytest.raises((ValueError, BoxError)):
            analyze.prepare(tmp_path, Job(question="sum", files=[path]), 64)
    with pytest.raises(ValueError, match="Remote"):
        asyncio.run(analyze.analyze(job, {}, Settings(), "https://example.org"))


def test_upload_rejected_before_multipart_parse():
    async def unbounded():
        pytest.fail("Should not start reading unbounded body")
        yield b""

    async def check():
        t = httpx.ASGITransport(app=create_app(Settings(max_file_bytes=20), manager=object()))
        async with httpx.AsyncClient(transport=t, base_url="http://test") as client:
            for path in ["/v1/datasets", "/v1/sessions/id/files"]:
                response = await client.post(
                    path, content=unbounded(), headers={"Content-Type": "multipart/form-data"}
                )
                assert response.status_code == 411
                too_large = await client.post(
                    path, content=b"x", headers={"Content-Length": "500000"}
                )
                assert too_large.status_code == 413

    asyncio.run(check())
