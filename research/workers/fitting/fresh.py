"""Rebuild 1m causal liquidity, anchors and monthly models on a separate study tape."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "btc_mbt_2025_2026"
ENGINE = HERE.parent / "market/engine_r216"
DATA = HERE / "dynamic_data"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "jit")
os.environ["JAX_PLATFORMS"] = "cpu"
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(STUDY / "dynamic_code"), str(STUDY)]
import dynamic_forecast as fc
from dynamic_forecast import np, pd

fc.OUT = DATA


def digest(path):
    """Fingerprint the complete immutable source or output."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def liquidity():
    """Run the native nine-estimator stage on the entire newly built 1m tape.

    At 1m the physical input is the model bar itself. Use precisely the same
    estimator, prices and session labels as engine_features.run('liquidity'),
    without allocating unrequested 5m and 15m aggregation frames.
    """
    # The historical loader normally puts compiled Numba code beside the
    # registered source. Redirect only that cache; retain its reference modules.
    from unittest.mock import patch

    native_dir = STUDY.parents[1] / "outputs/native_candidates/original_liquidity"
    sys.path.insert(0, str(native_dir))
    import preflight
    import isolated_launch

    registered = isolated_launch.isolate

    def scratch_cache():
        """Keep the registered compiler shim while redirecting its disposable cache."""
        with patch.object(preflight, "HERE", HERE):
            return registered()

    isolated_launch.isolate = scratch_cache
    import engine_features as ef

    inputs = sorted((ENGINE / "paired").glob("*.parquet"))
    if len(inputs) != 25 or not (ENGINE / "ready.json").is_file():
        raise ValueError("The fresh tape is incomplete")
    clock = pd.concat([pd.read_parquet(path) for path in inputs]).sort_index()
    cutoff = pd.Timestamp("2026-11-21", tz="UTC")
    clock = clock.loc[clock.index < cutoff]
    expected = pd.date_range(clock.index.min(), clock.index.max(), freq="min")
    if not clock.index.equals(expected):
        raise ValueError("Discontinuous UTC minute clock")
    physical = ef.physical_input(clock)
    del clock
    gc.collect()
    ctx = ef.environment()
    estimates, checks = ef.minute_liquidity.estimators(
        ctx, ef.minute_liquidity.native_roll(ctx), physical
    )
    estimates["interval_start"] = physical.interval_start
    estimates["session_end_date"] = physical.session_end_date
    estimates["signal_segment_id"] = physical.signal_segment_id
    for leg in ("etf", "futures"):
        p = physical[leg + "_close"]
        estimates["log_" + leg] = np.log(p.where(p.gt(0)))
    dest = ENGINE / "features/1m/BTC"
    src_months = {}
    for name, group in estimates.groupby(physical.interval_start.dt.to_period("M"), sort=True):
        path = dest / str(name) / "liquidity.parquet"
        fc.save(group, path)
        src_months[str(name)] = {
            "rows": len(group),
            "paired_sha": digest(ENGINE / "paired" / f"{name}.parquet"),
            "liquidity_sha": digest(path),
        }
    fc.save_json(
        {
            "completed": True,
            "checks": checks,
            "months": src_months,
            "engine_features_sha": digest(Path(ef.__file__)),
        },
        HERE / "liquidity_ready.json",
    )
    print("LIQUIDITY_READY", len(estimates), flush=True)


def anchors():
    """Re-estimate initial segment OLS anchors, adjusted prices and common valid mask."""
    if not (HERE / "liquidity_ready.json").is_file():
        raise ValueError("Fresh liquidity is incomplete")
    while not (ENGINE / "cutoff_ready.json").is_file():
        if os.environ.get("BTC_MBT_ORDERED_WORKFLOW") == "1":
            raise FileNotFoundError(f"Market stage did not produce {ENGINE / 'cutoff_ready.json'}")
        time.sleep(2)
    # The first market build can finish its full provider files before its
    # published research cutoff is certified. Recompute if the initial input
    # included any later rows, including closed placeholder minutes.
    import pyarrow.parquet as pq

    month = "2026-11"
    final_rows = pq.ParquetFile(ENGINE / "paired" / f"{month}.parquet").metadata.num_rows
    evidence = json.loads((HERE / "liquidity_ready.json").read_text(encoding="utf8"))
    if final_rows != evidence["months"][month]["rows"]:
        print("Rebuilding nine liquidity factors on the certified source cutoff", flush=True)
        liquidity()
    fc.freeze_inputs(1, ENGINE)
    raw = DATA / "raw/1m.parquet"
    info = {
        "raw_sha256": digest(raw),
        "anchor_sha256": {
            method: digest(DATA / "anchors/1m" / f"{method}.parquet") for method in fc.METHODS
        },
    }
    fc.save_json(info, DATA / "final_oos_feed_1m.json")
    fc.save_json(info, HERE / "anchors_ready.json")
    print("ANCHORS_READY", info["raw_sha256"], flush=True)


def train(method, months):
    """Re-estimate all three models from scratch; reuse only this run's proven completed folds."""
    if not (HERE / "anchors_ready.json").is_file():
        raise ValueError("Fresh model inputs are incomplete")
    cols = [
        "row_id",
        "date",
        "joint_observed",
        "contract",
        "available_at",
        "interval_start",
        "signal_segment_id",
        "log_etf",
        "log_futures",
        method + "_etf",
        method + "_futures",
    ]
    raw = pd.read_parquet(DATA / "raw/1m.parquet", columns=cols)
    anchor = pd.read_parquet(DATA / "anchors/1m" / f"{method}.parquet")
    merged = pd.concat([raw, anchor], axis=1)
    del anchor, raw
    window = fc.calendar(merged, months)
    for month, dates in window.items():
        if dates is None:
            raise ValueError(f"Uncalibrated fold {month}")
        dest = DATA / "fits/1m" / method / f"{month}.parquet"
        done = dest.with_suffix(".json")
        if dest.is_file() and done.is_file():
            meta = json.loads(done.read_text())
            if (
                meta.get("fresh_run") == "20261125"
                and meta.get("network_parameters")
                and "gaussian_variances" in meta
            ):
                continue
        t = time.monotonic()
        g = merged.loc[merged.date.between(dates[0][0], dates[2][-1])].copy()
        print("FIT_START", method, month, len(g), flush=True)
        fc.one(g, method, 1, dates, dest)
        meta = json.loads(done.read_text())
        meta.update(fresh_run="20261125", refit_seconds=round(time.monotonic() - t, 3))
        fc.save_json(meta, done)
        print(
            "FIT_FINISH",
            method,
            month,
            meta["training_observations"],
            meta["refit_seconds"],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["liquidity", "anchors", "train"])
    ap.add_argument("--method", choices=fc.METHODS)
    ap.add_argument("--months", nargs="+", default=[f"2025-{n:02}" for n in range(3, 13)])
    args = ap.parse_args()
    if args.task == "train":
        train(args.method, args.months)
    elif args.task == "liquidity":
        liquidity()
    else:
        anchors()
