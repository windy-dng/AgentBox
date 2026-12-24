"""Print a matrix only. Never switch to a remote model automatically."""

import json
from pathlib import Path

import yaml


def matrix(path: Path) -> list[dict]:
    spec = yaml.safe_load(path.read_text(encoding="utf8"))
    base = spec["baseline"]
    result = [base]
    for row in spec["variants"]:
        if set(row) - set(base) or sum(base[k] != v for k, v in row.items()) != 1:
            raise ValueError("change exactly one factor")
        result.append({**base, **row})
    return result


if __name__ == "__main__":
    print(json.dumps(matrix(Path("docs/ablation.yml")), indent=2))
