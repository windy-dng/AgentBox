"""Download only the published validation data. No repository clone, code or install."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

API = "https://api.github.com/repos/InfiAgent/InfiAgent/contents/examples/DA-Agent/data"
RAW = "https://raw.githubusercontent.com/InfiAgent/InfiAgent/main/examples/DA-Agent/data"
ROOT = Path(__file__).resolve().parents[1] / "data" / "dabench"


def get(url: str) -> bytes:
    for n in range(3):
        try:
            with urlopen(url, timeout=30) as r:
                data = r.read(64 * 1024**2 + 1)
                if len(data) > 64 * 1024**2:
                    raise ValueError("Unexpected size")
                return data
        except OSError:
            if n == 2:
                raise
            time.sleep(1 + n)
    raise RuntimeError("network")


def fetch(item: tuple[str, str, int]) -> tuple[str, str]:
    name, expected, size = item
    p = ROOT / name
    if p.is_symlink() or p.parent.is_symlink():
        raise ValueError("not a regular path")
    p.parent.mkdir(exist_ok=True, parents=True)
    data = p.read_bytes() if p.exists() else get(RAW + "/" + quote(name))
    actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
    if actual != expected or len(data) != size:
        raise ValueError(f"Git blob mismatch: {name}")
    if not p.exists():
        with p.open("xb") as f:
            f.write(data)
    return name, hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, choices=[RAW])
    ap.parse_args()
    if ROOT.is_symlink():
        raise SystemExit("Invalid destination")
    idx = json.loads(get(API))
    rows = [
        (it["name"], it["sha"], it["size"])
        for it in idx
        if it["name"] in {"da-dev-labels.jsonl", "da-dev-questions.jsonl"}
    ]
    tables = json.loads(get(API + "/da-dev-tables"))
    for it in tables:
        name = it["name"]
        if (
            it["type"] == "file"
            and name.lower().endswith(".csv")
            and Path(name).name == name
            and not any(c in name for c in ":/\\")
        ):
            rows.append(("da-dev-tables/" + name, it["sha"], it["size"]))
    if not len(rows) > 2 or sum(r[2] for r in rows) > 512 * 1024**2:
        raise ValueError("unexpected index")
    print("Published files", len(rows), "bytes", sum(r[2] for r in rows), flush=True)

    def checked(item: tuple[str, str, int]) -> tuple[str, str]:
        try:
            return fetch(item)
        except (OSError, ValueError) as e:
            print("unavailable", item[0], str(e), flush=True)
            return item[0], ""

    with ThreadPoolExecutor(max_workers=4) as pool:
        hash_map = dict(pool.map(checked, rows))
    if not all(hash_map.values()):
        raise SystemExit("incomplete, rerun to resume")
    (ROOT / "manifest.json").write_text(
        json.dumps(dict(source=RAW, sha256=hash_map), indent=2), encoding="utf8"
    )
    print("Verified", len(hash_map))


if __name__ == "__main__":
    main()
