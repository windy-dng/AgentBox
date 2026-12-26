"""Check that the archived examples reproduce the public tables without private traces."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


@pytest.mark.parametrize(
    ("example", "page"),
    [("compare_evidence.py", "evidence-study.md"), ("replay_sales.py", "sales-replay.md")],
)
def test_public_example_matches_page(example: str, page: str, tmp_path: Path) -> None:
    # Start in an empty directory, without site-packages or the repository on sys.path.
    content = subprocess.check_output(
        [sys.executable, "-B", "-I", "-S", "-X", "utf8", str(ROOT / "examples" / example)],
        cwd=tmp_path,
        text=True,
        encoding="utf8",
        timeout=20,
    )
    assert content == (DOCS / page).read_text("utf8")
    assert not list(tmp_path.iterdir())


def test_public_exports_match_and_contain_no_prompts_or_code() -> None:
    summary = json.loads((DOCS / "evidence-scores.json").read_text("utf8"))
    demo = json.loads((DOCS / "sales-diagnostics.json").read_text("utf8"))
    assert set(summary) == {
        "batch",
        "split",
        "model",
        "seed",
        "config_sha256",
        "source",
        "pairs",
    }
    assert summary["source"] == demo["source"]
    assert summary["model"] == demo["model"]["model"]
    assert len(summary["config_sha256"]) == len(set(summary["config_sha256"])) == 2
    for fingerprint in [*summary["config_sha256"], *summary["source"].values()]:
        assert re.fullmatch("[0-9a-f]{64}", fingerprint)
    for pair in summary["pairs"]:
        assert set(pair) == {"auto", "strict", "aligned"}
        assert type(pair["aligned"]) is bool
        for row in (pair["auto"], pair["strict"]):
            assert set(row) == {"matched", "verification", "error", "retry", "turns", "tokens"}
    assert set(demo) == {
        "fixture_sha256",
        "prompt_version",
        "source",
        "complete",
        "cases",
        "image",
        "model",
    }
    for case in demo["cases"]:
        assert set(case) == {
            "scenario",
            "passed",
            "execution_errors",
            "error",
            "verification",
            "evidence_step",
            "corrections",
            "fields",
            "injected",
            "model_calls",
            "steps",
            "checkpoints",
        }
        for step in case["steps"]:
            assert set(step) == {
                "source",
                "messages_before",
                "provider_usage",
                "status",
                "has_output_fields",
            }
            if step["source"] == "local_qwen":
                assert set(step["provider_usage"]) == {"prompt_tokens", "completion_tokens"}
        for point in case["checkpoints"]:
            assert set(point) == {
                "step",
                "messages",
                "codes",
                "statuses",
                "digests",
                "variables",
                "evidence_retry",
                "usage_complete",
                "finished",
            }
            assert all(type(point[k]) is int for k in ("messages", "codes", "variables", "digests"))
