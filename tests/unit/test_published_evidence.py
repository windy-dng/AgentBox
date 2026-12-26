"""Check that the archived examples reproduce the public tables without private traces."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


@pytest.mark.parametrize(
    ("example", "flags", "page"),
    [
        ("compare_evidence.py", [], "evidence-study.md"),
        ("replay_sales.py", [], "sales-replay.md"),
        ("replay_sales.py", ["--retest"], "sales-replay-v131.md"),
    ],
)
def test_public_example_matches_page(
    example: str, flags: list[str], page: str, tmp_path: Path
) -> None:
    # Start in an empty directory, without site-packages or the repository on sys.path.
    content = subprocess.check_output(
        [sys.executable, "-B", "-I", "-S", "-X", "utf8", str(ROOT / "examples" / example), *flags],
        cwd=tmp_path,
        text=True,
        encoding="utf8",
        timeout=20,
    )
    assert content == (DOCS / page).read_text("utf8")
    assert not list(tmp_path.iterdir())


def test_retest_records_are_comparable_without_replacing_the_first_failure() -> None:
    base, retest, columns = [
        json.loads((DOCS / name).read_text("utf8"))
        for name in (
            "sales-diagnostics.json",
            "sales-diagnostics-v131.json",
            "column-diagnostics.json",
        )
    ]
    assert base["model"] == retest["model"] == columns["model"]
    assert base["image"] == retest["image"] == columns["image"]
    assert base["fixture_sha256"] == retest["fixture_sha256"]
    assert base["source"]["agent_sha256"] != retest["source"]["agent_sha256"]
    assert columns["source"] == retest["source"]
    assert base["cases"][-1]["error"] == "group_sum_mismatch"
    assert retest["cases"][-1]["verification"] == "group_sum_matched"
    for prior, newer in zip(base["cases"], retest["cases"], strict=True):
        n = prior["injected"]
        assert n == newer["injected"] and prior["steps"][:n] == newer["steps"][:n]
    file = (ROOT / "examples/sales.csv").read_bytes().replace(b"\r\n", b"\n")
    modified = file.replace(b"month,amount\n", b"month,amount \n", 1)
    assert columns["complete"] and columns["fixture_sha256"] == hashlib.sha256(modified).hexdigest()
    assert len(columns["cases"]) == 2
    for enabled, case in zip((False, True), columns["cases"], strict=True):
        assert case["column_hints"] == enabled
        assert case["injected_actions"] == 1 and case["turn_statuses"][0] == "error"
        assert case["model_calls"] == len(case["usage"]) == len(case["turn_statuses"]) - 1
        assert case["hints"] == (["whitespace"] if enabled else [])
        assert case["verified"] and case["fields"] == retest["cases"][0]["fields"]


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
