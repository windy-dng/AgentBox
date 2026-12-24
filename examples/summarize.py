"""Recompute paired whole-question scores from anonymous benchmark counts."""

import json
from pathlib import Path
from statistics import mean


def main() -> None:
    path = Path(__file__).resolve().parents[1] / "docs" / "scores.json"
    groups = json.loads(path.read_text(encoding="utf-8"))
    if len(groups) != 7 or any(len(rows) != 207 for rows in groups.values()):
        raise ValueError("Expected seven sets of 207 paired observations")
    baseline = groups["结构化 CodeAct"]
    for title, rows in groups.items():
        if any(ok not in (0, 1) or type(tok) is not int or tok < 0 for ok, tok in rows):
            raise ValueError("Invalid score or token count")
        hits = sum(ok for ok, _ in rows)
        cost = mean(tok for _, tok in rows)
        gain = sum(a[0] > b[0] for a, b in zip(baseline, rows))
        loss = sum(a[0] < b[0] for a, b in zip(baseline, rows))
        print(
            f"{title}: {hits}/{len(rows)} ({hits / len(rows):.2%}), "
            f"{cost:.1f} tokens, baseline-only {gain}, variant-only {loss}"
        )


if __name__ == "__main__":
    main()
