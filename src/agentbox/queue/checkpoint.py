"""Data-only task input contract and JSON checkpoint format, never pickle."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentbox.errors import BoxError


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    state: dict[str, Any]
    session_id: str
    generation: int
    files: dict[str, str] = Field(default_factory=dict)
    # True across the exec -> checkpoint gap. A reclaimed dirty session must not
    # reuse uncommitted, possibly non-idempotent Python mutations.
    dirty: bool = False

    def encode(self) -> str:
        return json.dumps(self.model_dump(mode="json"), allow_nan=False, separators=(",", ":"))


def file_names(files: list[str]) -> list[str]:
    if len(files) > 32:
        raise BoxError("TOO_MANY_FILES", "At most 32 datasets per task", 413)
    seen: set[str] = set()
    names = []
    for spec in files:
        if (
            not isinstance(spec, str)
            or not spec
            or len(spec) > 512
            or not re.fullmatch(r"[\w .()/+=-]+", spec)
        ):
            raise BoxError("INVALID_PATH", "Unsupported dataset path")
        path = PurePosixPath(spec)
        if path.is_absolute() or any(
            p in ("", ".", "..") or p.rstrip(" .") != p for p in spec.split("/")
        ):
            raise BoxError("INVALID_PATH", "Expected a relative dataset path")
        if path.suffix.lower() not in (".csv", ".xlsx"):
            raise BoxError("INVALID_PATH", "Only .csv and .xlsx datasets are allowed")
        if path.name.casefold() in seen:
            raise BoxError("INVALID_PATH", "Duplicate dataset basename")
        seen.add(path.name.casefold())
        names.append(path.name)
    return names


def load_inputs(directory: Path, files: list[str], limit: int) -> dict[str, bytes]:
    """DATA_DIR is operator-curated and read-only. It must contain no secrets."""
    names = file_names(files)
    if not names:
        return {}
    root = Path(directory).resolve(strict=True)
    buf: dict[str, bytes] = {}
    for src, name in zip(files, names, strict=True):
        candidate = root
        for part in src.split("/"):
            candidate /= part
            if candidate.is_symlink():
                raise BoxError("INVALID_PATH", "Symlinked dataset")
        if not candidate.resolve().is_relative_to(root) or not candidate.is_file():
            raise BoxError("INVALID_PATH", "Missing dataset or outside DATA_DIR")
        with candidate.open("rb") as stream:
            block = stream.read(limit + 1)
        if len(block) > limit:
            raise BoxError("INPUT_TOO_LARGE", "Task datasets exceed the combined byte limit", 413)
        if not block:
            raise BoxError("INVALID_INPUT", "Dataset is empty")
        limit -= len(block)
        buf[name] = block
    return buf


def manifest(inputs: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
