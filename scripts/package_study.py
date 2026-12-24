"""Bundle one completed public study with its matching source. No service connections."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from check_batch import audit_batch
from checkpoint_source import collect
from feedback_pairs import report as feedback_report
from holdout_review import PLAN, REFERENCE, review, sample_review
from run_dabench import BATCH, ID, ROOT, publish, source_identity
from study_report import describe, prefix


def package(batch_id: str) -> Path:
    os.chdir(ROOT)
    if not re.fullmatch(ID, batch_id):
        raise ValueError("Invalid batch ID")
    batch = BATCH / batch_id
    # Raw answers and traces are scoped to this one independently verified public suite.
    verified = audit_batch(batch_id)
    info, groups = prefix(batch_id)
    spec = info["plan"]
    if spec["stage"] not in ("tune", "holdout") or info["source"] != source_identity():
        raise ValueError("Expected unchanged study source")
    if spec["manifest"] != "c1c6fe38e2c97ee7440d18108d1c9a1d35ad927d6a79bb4f4523691ad8667e87":
        raise ValueError("Unexpected public dataset")
    if spec["stage"] == "holdout":
        publish(batch / "table-review.md", review(info, groups))
        publish(batch / "sample-review.md", sample_review(info, groups))
    results = describe(info, groups)
    publish(batch / "study.md", results)
    publish(batch / "verified.md", verified)
    publish(batch / "feedback.md", feedback_report(batch_id))
    dest = ROOT / "results" / f"agentbox-{spec['stage']}-{batch_id}.zip"
    files = set(collect())
    if spec["stage"] == "holdout":
        files.update(
            [
                ROOT / PLAN,
                ROOT / REFERENCE,
                ROOT / batch / "table-review.md",
                ROOT / batch / "sample-review.md",
            ]
        )
        extra = "[按表比较](table-review.md) · [独立复算](sample-review.md) · [错误详情对照](feedback.md)"
        if (batch / "findings.md").is_file():
            extra += " · [实验复盘](findings.md)"
        publish(batch / "progress.md", results + "\n" + extra + "\n")
        files.add(ROOT / batch / "progress.md")
        for attempt in batch.glob("attempt-*.json"):
            if not re.fullmatch(r"attempt-\d{8}T\d{6}\.\d{6}Z\.json", attempt.name):
                continue
            if attempt.is_symlink():
                raise ValueError("Invalid attempt path")
            prior = json.loads(attempt.read_bytes())
            if (
                prior.get("status") != "incomplete"
                or prior.get("cleanup") != "completed"
                or attempt.name != f"attempt-{prior.get('updated_at')}.json"
                or set(prior) - set(info) - {"error"}
                or any(
                    prior.get(k) != info[k]
                    for k in ("id", "plan", "binding", "runs", "source", "environment")
                )
            ):
                raise ValueError("Recovery evidence belongs to a different experiment")
            files.add(ROOT / attempt)
        for name in ("holdout-unit.txt", "holdout-unit.xml", "holdout-quality.txt"):
            file = ROOT / "results" / name
            if file.is_file():
                files.add(file)
    for key in [
        "batch.json",
        "paired.md",
        "verified.md",
        "study.md",
        "feedback.md",
        "baseline-review.md",
        "findings.md",
        "holdout-plan.json",
    ]:
        file = batch / key
        if file.is_file():
            files.add(ROOT / file)
    for file in batch.glob("warmup-*.json"):
        if re.fullmatch(r"warmup-\d{8}T\d{6}\.\d{6}Z\.json", file.name):
            files.add(ROOT / file)
    for folder, rows in groups:
        for name in ["frozen.json", "summary.json", "per_question.jsonl"]:
            files.add(ROOT / folder / name)
        for r in rows:
            files.add(ROOT / folder / f"trace_{r['id']}.json")
    for name in ["study-unit.txt", "study-unit.xml", "study-quality.txt"]:
        if (ROOT / "results" / name).is_file():
            files.add(ROOT / "results" / name)
    tmp = dest.with_name("." + uuid4().hex + ".tmp")
    with ZipFile(tmp, "x", ZIP_DEFLATED) as z:
        for f in sorted(files):
            if f.is_symlink() or not f.is_file() or not f.resolve().is_relative_to(ROOT):
                raise ValueError("Unsafe archive input")
            payload = f.read_bytes()
            if f.is_relative_to(ROOT / "results" / "eval") and any(
                flag in payload
                for flag in (b"Bearer ", b"PRIVATE KEY", b"AGENTBOX_API_KEYS=", b"LLM_API_KEY=")
            ):
                raise ValueError("Check model output before including it")
            z.writestr(f.relative_to(ROOT).as_posix(), payload)
    with ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise ValueError("Archive integrity check failed")
        for f in files:
            if z.read(f.relative_to(ROOT).as_posix()) != f.read_bytes():
                raise ValueError("Archive readback failed")
    os.replace(tmp, dest)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    publish(dest.with_suffix(".sha256"), f"{sha}  {dest.name}\n")
    print(dest.name, len(files), sha)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_id")
    package(parser.parse_args().batch_id)
