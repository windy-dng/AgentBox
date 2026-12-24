"""Local source and verification snapshot. Excludes inputs, credentials and virtualenv."""

import hashlib
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "agentbox-source.zip"


def collect() -> list[Path]:
    candidates = [
        ROOT / name
        for name in (
            "README.md",
            "PROJECT_SPEC.md",
            "pyproject.toml",
            "Dockerfile",
            ".gitignore",
            ".dockerignore",
            ".env.example",
            "docker-compose.yml",
            "results/local-unit.txt",
            "results/local-unit.xml",
            "results/llm-unit.txt",
            "results/llm-unit.xml",
            "results/llm-quality.txt",
            "results/pilot-unit.txt",
            "results/pilot-unit.xml",
            "results/pilot-quality.txt",
            "results/eval-probes/20261223T111550.627380Z/replay.json",
            "results/eval-probes/20261223T111908.236681Z/replay.json",
            "results/eval-probes/20261223T101431.405121Z/probe.json",
            "results/eval-probes/20261223T101710.354953Z/probe.json",
            "results/eval-probes/pilot-reference.json",
            "results/eval-probes/comparison.md",
            "results/experiments/20261223T101828.510999Z/batch.json",
            "results/dependencies.json",
            "results/image-check.txt",
            "results/eval/dataset-audit.json",
            "results/eval/input-preview.json",
            "data/dabench/manifest.json",
            "data/dabench/splits.json",
            "results/quality.txt",
            "results/transfer-retest.txt",
            "results/docker-local/20261223T084649056321Z/report.json",
            "results/docker-local/20261223T084649056321Z/redis.xml",
            "results/docker-local/20261223T084649056321Z/combined.xml",
            "results/docker-local/20261223T084649056321Z/sandbox.xml",
            "results/docker-local/comparison.md",
            "results/docker-local/20261223T095942669071Z/report.json",
            "results/docker-local/20261223T095942669071Z/redis.xml",
            "results/docker-local/20261223T095942669071Z/sandbox.xml",
            "results/docker-local/20261223T095942669071Z/combined.xml",
            "results/docker-local/20261223T095942669071Z/redis.txt",
            "results/docker-local/20261223T095942669071Z/sandbox.txt",
            "results/docker-local/20261223T095942669071Z/combined.txt",
            "results/docker-access.json",
            "results/verify-launcher.txt",
            "results/lease-retest.txt",
            "results/eval-evidence-tests.txt",
            "results/image-recheck.txt",
            "results/eval/comparison.md",
            "results/eval/matrix.json",
        )
    ]
    # Only the audited public pilot. Never include custom analyses, arbitrary runs or secrets.
    pilot = ROOT / "results/experiments/20261223T102938.982323Z"
    for name in (
        "batch.json",
        "paired.md",
        "verified.md",
        "pilot.md",
        "warmup-20261223T103005.143012Z.json",
    ):
        candidates.append(pilot / name)
    for suffix in ("356", "381", "388", "392"):
        run = ROOT / "results/eval" / f"20261223T102939.070{suffix}Z"
        for name in (
            "frozen.json",
            "per_question.jsonl",
            "summary.json",
            *(f"trace_{q}.json" for q in (425, 651, 214, 249, 427)),
        ):
            candidates.append(run / name)
    for directory in (
        "src",
        "tests",
        "scripts",
        "bench",
        "sandbox_image",
        "docs",
        "deploy",
        ".github/workflows",
    ):
        for p in (ROOT / directory).rglob("*"):
            if p.suffix in {".py", ".md", ".yml", ".yaml"} or p.name in {
                "requirements.txt",
                "Dockerfile",
                "runtime.json",
            }:
                candidates.append(p)
    return sorted(
        p
        for p in candidates
        if p.is_file()
        and not p.is_symlink()
        and p.resolve().is_relative_to(ROOT)
        and "__pycache__" not in p.parts
    )


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    path = OUT.with_suffix(".new.zip")
    files = collect()
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    with ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise RuntimeError("Invalid archive")
        for p in files:
            if z.read(p.relative_to(ROOT).as_posix()) != p.read_bytes():
                raise RuntimeError("Source changed while archiving")
    os.replace(path, OUT)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    OUT.with_suffix(".sha256").write_text(f"{digest}  {OUT.name}\n", encoding="ascii")
    print(OUT.name, len(files), "files checked", digest)


if __name__ == "__main__":
    main()
