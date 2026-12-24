import json
import random
from pathlib import Path


def freeze(root: Path, ids: list[int], manifest_sha256: str, seed: int = 20261213) -> dict:
    if len(set(ids)) != len(ids) or len(ids) <= 50:
        raise ValueError("need >50 distinct IDs")
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    split = dict(tune=order[:50], test=order[50:], seed=seed, manifest_sha256=manifest_sha256)
    file = root / "splits.json"
    if file.exists():
        if json.loads(file.read_text("utf8")) != split:
            raise ValueError("Frozen split changed")
    else:
        with file.open("x", encoding="utf8") as f:
            json.dump(split, f, indent=2)
    return split
