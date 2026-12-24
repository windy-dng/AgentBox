"""Fixed, independently written pilot checks. No inference and no model code execution."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import scipy
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentbox.eval.dabench import load  # noqa: E402
from agentbox.eval.splits import freeze  # noqa: E402


def audit_pilot() -> dict:
    data = ROOT / "data/dabench"
    q, labels, info = load(data)
    ids = freeze(data, list(q), info["manifest_sha256"])["tune"][:5]
    if (
        ids != [425, 651, 214, 249, 427]
        or info["manifest_sha256"]
        != "c1c6fe38e2c97ee7440d18108d1c9a1d35ad927d6a79bb4f4523691ad8667e87"
    ):
        raise ValueError("This reference is specific to the original public pilot split")

    def frame(i: int) -> pd.DataFrame:
        return pd.read_csv(data / "da-dev-tables" / q[i]["file_name"])

    weather = frame(425)
    z = frame(651)["Z"]
    lo, hi = z.quantile([0.25, 0.75], interpolation="linear")
    width = 1.5 * (hi - lo)
    news = frame(214)
    abc = news.loc[news.source == "abc-news"].copy()
    if abc.empty:
        raise ValueError("Expected source slug abc-news")
    length = abc["text"].str.replace(r"\s+", "", regex=True).str.len()
    salary = frame(249)[["number_of_doubles", "salary_in_thousands_of_dollars"]].dropna()
    r, p = pearsonr(salary.iloc[:, 0], salary.iloc[:, 1], alternative="two-sided")
    checks = {
        425: {"missing_values_count": str(int(weather["max_sust_wind"].isna().sum()))},
        651: {"outlier_count": str(int(((z < lo - width) | (z > hi + width)).sum()))},
        214: {k + "_length_corr": f"{abc[k].corr(length):.2f}" for k in ("neg", "neu", "pos")},
        249: {"correlation_coefficient": f"{r:.2f}", "p_value": f"{p:.4f}"},
        427: {"null_entries_count": str(int(frame(427)["min_p"].isna().sum()))},
    }
    return dict(
        kind="independent_reference_only",
        model_calls=0,
        manifest=info["manifest_sha256"],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        pandas=pd.__version__,
        scipy=scipy.__version__,
        assumptions=[
            "Default CSV missing values",
            "Linear quantiles, strict IQR bounds",
            "Source slug abc-news, remove all whitespace, pairwise Pearson",
            "Complete pairs, two-sided Pearson",
        ],
        diagnostic={
            "salary_pairs": len(salary),
            "unrounded_p": float(p),
            "abc_rows": len(abc),
            "literal_ABC_News_rows": int((news.source == "ABC News").sum()),
        },
        checks=[
            dict(
                id=i,
                independent=checks[i],
                public_labels=dict(labels[i]),
                unscored_fields=sorted(checks[i].keys() - dict(labels[i]).keys()),
                disagreements=[k for k, v in labels[i] if checks[i].get(k) != v],
            )
            for i in ids
        ],
    )


if __name__ == "__main__":
    result = audit_pilot()
    dest = ROOT / "results/eval-probes/pilot-reference.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["checks"])
