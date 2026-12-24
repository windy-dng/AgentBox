"""Read installed versions and verify trusted, hash-checked public benchmark inputs.

No installation, network requests, subprocesses, or generated code execution.
Run from the AgentBox root with PYTHONPATH=src.
"""

import io
import json
import platform
import tomllib
from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

OUT = Path("results")


def inspect_deps() -> dict:
    cfg = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf8"))
    groups = {
        "build": cfg["build-system"]["requires"],
        "runtime": cfg["project"]["dependencies"],
        **cfg["project"]["optional-dependencies"],
        "sandbox_specs_on_host_only": Path("sandbox_image/requirements.txt")
        .read_text()
        .splitlines(),
    }
    result = {"python": platform.python_version(), "platform": platform.system(), "groups": {}}
    for name, requirements in groups.items():
        records = []
        for raw in requirements:
            req = Requirement(raw)
            try:
                version = metadata.version(req.name)
            except metadata.PackageNotFoundError:
                version = None
            state = (
                "missing" if not version else "ok" if version in req.specifier else "incompatible"
            )
            records.append(
                dict(
                    requirement=raw,
                    version=version,
                    status=state,
                    source=f"https://pypi.org/project/{req.name}/",
                )
            )
        result["groups"][name] = records
        print(name, [(e["requirement"], e["status"]) for e in records if e["status"] != "ok"])
    return result


def check_inputs(root: Path) -> dict:
    from agentbox.agent.prompts import _agentbox_preview
    from agentbox.eval.dabench import load

    questions, _, audit = load(root)
    tables = {row["file_name"] for row in questions.values()}
    details = []
    for name in sorted(tables):
        try:
            with redirect_stdout(io.StringIO()) as output:
                _agentbox_preview([name], str(root / "da-dev-tables") + "/")
            preview = json.loads(output.getvalue())
            assert preview["file"] == name and len(preview["shape"]) == 2
            details.append({"file": name, "shape": preview["shape"], "ok": True})
        except Exception as exc:
            details.append({"file": name, "ok": False, "error": type(exc).__name__})
    return dict(
        kind="trusted_input_preview_only",
        model_calls=0,
        manifest_sha256=audit["manifest_sha256"],
        tables=len(tables),
        passed=sum(row["ok"] for row in details),
        details=details,
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "dependencies.json").write_text(json.dumps(inspect_deps(), indent=2), encoding="utf8")
    root = Path("data/dabench")
    if not (root / "manifest.json").exists():
        print("No local manifest. Skipped table validation.")
        return
    result = check_inputs(root)
    (OUT / "eval").mkdir(exist_ok=True)
    (OUT / "eval" / "input-preview.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("CSV previews", result["passed"], "/", result["tables"])
    if result["passed"] != result["tables"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
