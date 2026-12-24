"""Read the published DA-Agent validation files. Only question fields go to the model."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agentbox.queue.checkpoint import file_names


def read_index(p: Path) -> dict[int, dict[str, Any]]:
    rows = {}
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        v = json.loads(line)
        if type(v["id"]) is not int or v["id"] in rows:
            raise ValueError("duplicate or invalid id")
        rows[v["id"]] = v
    return rows


def load(
    root: Path,
) -> tuple[dict[int, dict[str, Any]], dict[int, list[list[str]]], dict[str, Any]]:
    files = json.loads((root / "manifest.json").read_text(encoding="utf8"))["sha256"]
    for name, sha in files.items():
        p = root / name
        if (
            not p.resolve().is_relative_to(root.resolve())
            or p.is_symlink()
            or hashlib.sha256(p.read_bytes()).hexdigest() != sha
        ):
            raise ValueError(f"Dataset verification failed: {name}")
    names = ["da-dev-questions.jsonl", "da-dev-labels.jsonl"]
    if not set(names) <= files.keys():
        raise ValueError("incomplete manifest")
    q, label_rows = (read_index(root / n) for n in names)
    if q.keys() != label_rows.keys():
        raise ValueError("question/label ID mismatch")
    labels = {i: row["common_answers"] for i, row in label_rows.items()}
    mismatch = []
    duplicates = []
    empty = []
    tables = set()
    for i, row in q.items():
        f = row["file_name"]
        if file_names([f]) != [f] or "da-dev-tables/" + f not in files:
            raise ValueError(f"bad or missing table {i}")
        tables.add(f)
        if not labels[i] or not all(len(x) == 2 and isinstance(x[0], str) for x in labels[i]):
            raise ValueError(f"bad label {i}")
        if len(dict(labels[i])) != len(labels[i]):
            duplicates.append(i)
        if any(v == "" for _, v in labels[i]):
            empty.append(i)
        if set(re.findall(r"@(\w+)\[", row["format"])) != set(dict(labels[i])):
            mismatch.append(i)
    audit = dict(
        questions=len(q),
        labels=len(label_rows),
        files_verified=len(files),
        csv_files=sum(n.endswith(".csv") for n in files),
        csv_referenced=len(tables),
        format_field_differences=mismatch,
        duplicate_label_names=duplicates,
        empty_value_ids=empty,
        manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
    )
    return q, labels, audit
