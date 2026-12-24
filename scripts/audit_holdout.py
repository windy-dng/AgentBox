"""Six fixed public-table calculations. No access to an Agent or generated code."""

from __future__ import annotations

import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path
from statistics import median

import pandas as pd
import scipy
import sklearn
from scipy.stats import f_oneway, ttest_ind, zscore
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentbox.eval.dabench import load  # noqa: E402
from agentbox.eval.splits import freeze  # noqa: E402


def calculate() -> dict:
    data = ROOT / "data/dabench"
    questions, _, audit = load(data)
    manifest = audit["manifest_sha256"]
    if manifest != "c1c6fe38e2c97ee7440d18108d1c9a1d35ad927d6a79bb4f4523691ad8667e87":
        raise ValueError("Unsupported data release")
    split = freeze(data, list(questions), manifest)
    seen = {questions[i]["file_name"] for i in split["tune"]}
    cases = [
        [i for i in split["test"] if (questions[i]["file_name"] in seen) == shared][:3]
        for shared in (True, False)
    ]
    if cases != [[14, 354, 428], [35, 550, 419]]:
        raise ValueError("Unexpected sample order")

    def table(i: int, **kw) -> pd.DataFrame:
        return pd.read_csv(data / "da-dev-tables" / questions[i]["file_name"], **kw)

    values = table(14, dtype=str)
    high, low = values["High Price"], values["Low Price"]
    x = high.astype(float) - low.astype(float)
    decimal_mid = median([Decimal(hi) - Decimal(lo) for hi, lo in zip(high, low, strict=True)])
    family = table(354)["IsAlone"] + 2
    weather = table(428)
    years = [
        weather.loc[weather.year.eq(year), "damage_USD"].dropna() for year in range(2000, 2011)
    ]
    anova = f_oneway(*years)
    retention = table(35)["row retention time"].dropna()
    cols = [
        "Length",
        "Diameter",
        "Height",
        "Whole weight",
        "Shucked weight",
        "Viscera weight",
        "Shell weight",
    ]
    raw = table(550)[cols]
    clean = raw.fillna(raw.median())
    normalized = pd.DataFrame(MinMaxScaler().fit_transform(clean), columns=cols)
    normal = normalized.skew().between(-0.5, 0.5) & normalized.kurt().between(-2, 2)
    dates = table(419)
    weekdays = pd.to_datetime(dates.Date, format="%b %d, %Y").dt.dayofweek.lt(5)
    a, b = dates.Open[weekdays].dropna(), dates.Open[~weekdays].dropna()
    p = ttest_ind(a, b, equal_var=True, alternative="two-sided").pvalue
    return {
        "kind": "independent_holdout_reference",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest": manifest,
        "versions": dict(
            pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__
        ),
        "selection": cases,
        "references": {
            14: dict(
                price_range_mean=f"{x.mean():.2f}",
                price_range_median=f"{x.median():.2f}",
                price_range_std_dev=f"{x.std(ddof=1):.2f}",
            ),
            354: dict(average_familysize=f"{family.mean():.1f}"),
            428: dict(
                average_damage=[f"{s.mean():.2f}" for s in years],
                p_value=f"{anova.pvalue:.4f}",
                difference_type="significant" if anova.pvalue < 0.05 else "none",
            ),
            35: dict(removed_outliers_count=str(int((abs(zscore(retention)) > 3).sum()))),
            550: dict(
                missing_values_handled="Yes" if clean.notna().all().all() else "No",
                min_max_scaler_scale="0-1",
                distribution_type="Normal" if normal.all() else "Non-Normal",
            ),
            419: dict(
                weekday_mean_price=f"{a.mean():.2f}",
                weekend_mean_price=f"{b.mean():.2f}",
                p_value=f"{p:.4f}",
                significance="Yes" if p < 0.05 else "No",
            ),
        },
        "diagnostics": {
            "14_median_decimal": str(decimal_mid),
            "14_median_float": float(x.median()),
            "428_sample_sizes": [len(s) for s in years],
            "428_F": float(anova.statistic),
            "428_p": float(anova.pvalue),
            "550_initial_nulls": int(raw.isna().sum().sum()),
            "550_columns_passing_both_checks": int(normal.sum()),
            "419_p_equal_var": float(p),
            "419_p_welch": float(ttest_ind(a, b, equal_var=False).pvalue),
        },
    }


if __name__ == "__main__":
    result = calculate()
    out = ROOT / "results/eval-probes/holdout-reference.json"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    out.write_text(payload, encoding="utf8")
    print(payload)
