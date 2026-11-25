"""Run the fresh BTC inputs and 90 independent 2025 vintages, with resumable logs."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
RUN = HERE / "fresh.py"
MARKET = HERE.parent / "market/engine_r216"
METHODS = ("Roll_original", "Roll_log", "CS", "AR", "OHL", "CHL", "CHLO", "OHLC", "EDGE")
MONTHS = [f"2025-{i:02d}" for i in range(3, 13)]


def event(kind, **data):
    """Persist each transition independently so that progress can be audited."""
    row = {"utc": datetime.now(timezone.utc).isoformat(), "event": kind, **data}
    with (HERE / "events.jsonl").open("a", encoding="utf8") as out:
        print(json.dumps(row, ensure_ascii=False), file=out)
    print(row, flush=True)


def fit_one(method, month):
    """Use a long-lived worker to retain JAX compiled functions across vintages."""
    import contextlib
    import fresh

    file = HERE / "logs" / f"{method}.log"
    with (
        file.open("a", encoding="utf8", buffering=1) as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            fresh.train(method, [month])
        except BaseException:
            traceback.print_exc()
            raise
    return method, month


def main():
    """Start only after the market receipt is published and fail the run on a failed fit."""
    (HERE / "logs").mkdir(exist_ok=True)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    while not (MARKET / "ready.json").is_file():
        if os.environ.get("BTC_MBT_ORDERED_WORKFLOW") == "1":
            raise FileNotFoundError(f"Market stage did not produce {MARKET / 'ready.json'}")
        time.sleep(3)
    for job in ("liquidity", "anchors"):
        receipt = HERE / f"{job}_ready.json"
        if receipt.exists():
            continue
        event("start", stage=job)
        with (HERE / "logs" / f"{job}.log").open("a", encoding="utf8") as log:
            subprocess.run(
                [sys.executable, "-u", "-B", str(RUN), job],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        event("done", stage=job)
    # The machine has four logical CPUs. Leave capacity for account replay and
    # keep Gaussian/learned evaluation within a vintage in its original order.
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {
            pool.submit(fit_one, method, month): (method, month)
            for month in MONTHS
            for method in METHODS
        }
        for task in as_completed(jobs):
            method, month = task.result()
            event("fit_done", method=method, month=month)
    import fresh

    fresh.fc.save_json(
        {
            "months": MONTHS,
            "factors": METHODS,
            "suites": len(MONTHS) * len(METHODS),
            "models": ["ols", "classical", "learned"],
        },
        HERE / "fits_ready.json",
    )
    event("all_done")


if __name__ == "__main__":
    main()
