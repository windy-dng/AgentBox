"""Independent, fixed Python control for one reviewed trace. Does not run model-written code."""

from __future__ import annotations

import argparse
import asyncio
import csv
import inspect
import io
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]
from examples import verify_column_keys as trial  # noqa: E402


def measure() -> None:
    """Self-contained cell for the pinned table and the previously reviewed input choices."""
    import json

    import pandas as pd
    import sklearn
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("/workspace/data/series.csv")
    when = pd.to_datetime(df.iloc[:, 0], format="%b %d  %Y %I:%M:%S %p")
    seconds = when.astype("datetime64[ns]").astype("int64") // 10**9
    prediction_time = pd.Timestamp("2017-04-13 12:00:00").value // 10**9
    train, test = train_test_split(df.index, test_size=0.2, random_state=42)
    data = {
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "train_rows": len(train),
        "test_rows": len(test),
    }
    for mode, times in [("repeated", seconds // 10**9), ("once", seconds)]:
        x = df.iloc[:, :6].copy()
        x[x.columns[0]] = times
        y = df.iloc[:, 7]
        fit = LinearRegression().fit(x.loc[train], y.loc[train])
        # Deliberately keep the model's other zero inputs fixed in both controls.
        query = pd.DataFrame([[prediction_time, 0, 0, 0, 0, 0]], columns=x.columns)
        value = float(fit.predict(query)[0])
        data[mode] = {"distinct_train_times": int(times.loc[train].nunique()), "prediction": value}
    print(json.dumps(data, allow_nan=False))


def cell() -> str:
    return inspect.getsource(measure) + "\nmeasure()"


def summarize(private: dict, original: dict) -> dict:
    ref = json.loads((ROOT / "docs/column-keys.json").read_text("utf8"))
    trial.render(ref)
    if ref != original or private.get("batch") != original["batch"]:
        raise ValueError("Expected the reviewed trial")
    data = private["result"]
    a, b = data["repeated"], data["once"]
    if not (
        private["cell_sha256"] == trial.digest(cell().encode())
        and private["image"] == ref["image"]
        and private["table_sha256"] == ref["table_sha256"]
        and a["distinct_train_times"] == 1
        and b["distinct_train_times"] == data["train_rows"] == 76
        and data["test_rows"] == 20
        and all(math.isfinite(x["prediction"]) for x in (a, b))
    ):
        raise ValueError("Unexpected experiment configuration")
    return {
        "batch": original["batch"],
        "cell_sha256": private["cell_sha256"],
        "image": private["image"],
        "table_sha256": ref["table_sha256"],
        "pandas": data["pandas"],
        "sklearn": data["sklearn"],
        "train_rows": data["train_rows"],
        "test_rows": data["test_rows"],
        "unique_train_times_repeated": a["distinct_train_times"],
        "unique_train_times_once": b["distinct_train_times"],
        "same_integer": int(a["prediction"]) == int(b["prediction"]),
        "absolute_prediction_difference": abs(a["prediction"] - b["prediction"]),
    }


def audit(path: Path, batch: str) -> dict:
    from run_dabench import plan

    original = trial.audit(batch)
    private = json.loads(trial.read_trace(path, "control.json"))
    report = summarize(private, original)
    raw = trial.read_trace(trial.EVIDENCE / batch, "model.json")
    if trial.digest(raw) != original["model_trial"]["trace_sha256"]:
        raise ValueError("Model trace changed")
    result = json.loads(raw)["result"]
    returned = result["answers"]["predicted_agents"]
    if int(returned) != int(private["result"]["repeated"]["prediction"]):
        raise ValueError("Could not reproduce the integer from the original trace")
    _, (_, tasks, _, data) = plan("evidence")
    table = (data / "da-dev-tables" / tasks[original["question_id"]]["file_name"]).read_bytes()
    if trial.digest(table) != original["table_sha256"]:
        raise ValueError("Unexpected table for target check")
    keys = trial.base.literal_columns(result["trace"][2]["code"])
    if not keys:
        raise ValueError("The fitted columns were not found")
    reader = csv.reader(io.StringIO(table.decode("utf-8-sig"), newline=""))
    headers = [name.strip() for name in next(reader)]
    if len(headers) != len(set(headers)) or [headers.index(k.strip()) for k in keys] != [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
    ]:
        raise ValueError("Model columns differ from control")
    targets = [row[7].strip() for row in reader if row]
    if len(targets) != report["train_rows"] + report["test_rows"] or not all(targets):
        raise ValueError("Target column is incomplete")
    return {
        **report,
        "reproduced_original_integer": True,
        "control": path.name,
        "target_rows": len(targets),
        "target_distinct": len(set(targets)),
        "feature_count": len(keys) - 1,
    }


async def run(batch: str) -> None:
    from run_dabench import SANDBOX, configuration, plan

    from agentbox.eval.embedded import LocalSession
    from agentbox.eval.runner import stamp, write
    from agentbox.runtime.session_manager import SessionManager

    original = trial.audit(batch)
    trial.render(original)
    _, (_, tasks, _, data) = plan("evidence")
    table = (data / "da-dev-tables" / tasks[original["question_id"]]["file_name"]).read_bytes()
    if trial.digest(table) != original["table_sha256"]:
        raise ValueError("Unexpected input")
    settings = configuration(SANDBOX, "key_scale_" + uuid4().hex, original["configuration"])
    manager = SessionManager(settings)
    try:
        await manager.start()
        if manager.docker.image != original["image"]:
            raise ValueError("Unexpected sandbox image")
        async with LocalSession(manager) as box:
            await box.create_session()
            await box.upload("data/series.csv", table)
            out = await box.execute(cell())
            if out["status"] != "ok" or out.get("truncated"):
                raise ValueError("Control did not complete")
            record = dict(
                result=json.loads(out["stdout"]),
                batch=batch,
                image=manager.docker.image,
                table_sha256=trial.digest(table),
                cell_sha256=trial.digest(cell().encode()),
            )
        if manager.slots or await asyncio.to_thread(manager.docker.list_owned):
            raise RuntimeError("Residual test sessions")
    finally:
        await manager.shutdown()
    folder = trial.EVIDENCE / ("scale-" + stamp())
    folder.mkdir()
    write(folder / "control.json", record)
    print(json.dumps(audit(folder, batch), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--run-local", action="store_true")
    options.add_argument("--audit-local", metavar="SCALE_BATCH")
    args = parser.parse_args()
    os.chdir(ROOT)
    batch = json.loads((ROOT / "docs/column-keys.json").read_text("utf8"))["batch"]
    if args.run_local:
        asyncio.run(run(batch))
    elif args.audit_local:
        import re

        folder = trial.EVIDENCE / args.audit_local
        if (
            not re.fullmatch(r"scale-[0-9]{8}T[0-9]{6}\.[0-9]{6}Z", args.audit_local)
            or folder.is_symlink()
            or folder.resolve().parent != trial.EVIDENCE.resolve()
        ):
            raise ValueError("Unexpected control directory")
        print(json.dumps(audit(folder, batch), indent=2))
    else:
        print("Fixed two-fit control for the reviewed trial. No model, Docker or data calls.")
