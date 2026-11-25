"""Run original chapter-one factor implementations on minute observations from an actual dated pair."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys

HERE = Path(__file__).resolve().parent
REF = Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
registry = json.loads((REF / "config.active.json").read_text(encoding="utf-8-sig"))
components = Path(registry["research_root"])
deployer = components.parent / "by_deployment_20261117"
protocol_path = (
    components.parent / "exit_full_replay_20261115/hmm_sections/results/protocol.json"
)
sys.dont_write_bytecode = True
for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "cache")
sys.path[:0] = [str(Path(os.environ.get("BTC_MBT_DEPS") or (REF / ".deps")).expanduser().resolve()), str(REF), str(REF / "experiments")]
import numpy as np
import pandas as pd


def load(name, path):
    """Load the requested study source under a specific module name in the current interpreter."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def hash_file(path):
    """Compute the SHA-256 fingerprint of the source bytes for provenance checks."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(asset):
    """Run original chapter-one factor implementations on minute observations from an
    actual dated pair.
    """
    data = HERE.parent / "linear"
    inputs = sorted(data.glob(asset + "_2024-*.csv"))
    assert len(inputs) == 8
    original_sources = [
        deployer / "selected_strategy/features.py",
        protocol_path,
        REF / "config.active.json",
        components / "config.json",
        deployer / "runtime.py",
        deployer / "common.py",
    ]
    p = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    native = load("chapter_one_native", original_sources[0])
    original_sources.extend(native.sources())
    original_sources.extend((REF / "experiments/hmm_edge/vendor/bidask").glob("*.py"))
    cols = ["open", "high", "low", "close", "volume"]
    m = pd.concat([pd.read_csv(f) for f in inputs], ignore_index=True)
    assert len(m) == 11520 and m.open_time_ms.diff().iloc[1:].eq(60000).all()
    clock = pd.to_datetime(m.open_time_ms, unit="ms")
    frame = pd.DataFrame(
        dict(
            interval_start=clock,
            available_at=clock + pd.Timedelta(minutes=1),
            date=clock.dt.normalize(),
            contract=m.dated_symbol,
            signal_segment_id=0,
            signal_session="24h",
            dividend_cash_cumulative=0.0,
        )
    )
    assert frame.contract.nunique() == 1
    for target, source in (("etf", "spot"), ("futures", "dated")):
        for col in cols:
            frame[target + "_" + col] = m[source + "_" + col]
        frame[target + "_signal_close"] = frame[target + "_close"]
        frame[target + "_valid"] = (m[source + "_volume"] > 0) & (
            m[source + "_trades"] > 0
        )
    frame["joint_observed"] = frame.etf_valid & frame.futures_valid
    for target in ("etf", "futures"):
        frame.loc[
            ~frame[target + "_valid"],
            [
                target + "_" + c
                for c in ("open", "high", "low", "close", "signal_close")
            ],
        ] = np.nan
    print(
        asset,
        "computing original frozen baseline",
        len(frame),
        int(frame.joint_observed.sum()),
        flush=True,
    )
    base, initialization = native.original_features(
        SimpleNamespace(bars=lambda end: frame.copy()), p, str(frame.date.max().date())
    )
    chapter = REF / "experiments/liquidity_methods/inputs/unfixed_source"
    load("estimators", chapter / "estimators.py")
    seven = load("original_liquidity_suite", chapter / "features.py")
    edge = load(
        "original_edge_suite", REF / "experiments/hmm_edge/build_edge_features.py"
    )
    print(asset, "computing official seven OHLC and EDGE windows", flush=True)
    l7, audit, direct_examples = seven.build_liquidity(base, REF)
    ledge, edge_audit, _ = edge.build(base)
    ft = pd.DataFrame(
        dict(time_utc=base.interval_start, joint_observed=base.joint_observed)
    )
    summary = []
    for case in json.loads(
        (components / "config.json").read_text(encoding="utf-8-sig")
    )["candidate_ids"]["liquidity"]:
        f = base.copy()
        if case != "Roll_original":
            for leg in ("etf", "futures"):
                f["liquidity_" + leg] = (
                    ledge["hmm_edge_" + leg] if case == "EDGE" else l7[case + "_" + leg]
                ).to_numpy()
            print(asset, case, "native Kalman, Haar, DDIVF", flush=True)
            f, _ = native.price_values(f, case, "kalman")
            f = native.original_downstream(f, p)
        for leg in ("etf", "futures"):
            ft[case + "_" + leg] = f["liquidity_" + leg]
        ft[case + "_valid"] = f.common_valid
        valids = f.common_valid.astype(bool)
        summary.append(
            dict(
                asset=asset,
                case=case,
                spot_liquidity_finite=int(f.liquidity_etf.notna().sum()),
                future_liquidity_finite=int(f.liquidity_futures.notna().sum()),
                both_liquidity_finite=int(
                    f[["liquidity_etf", "liquidity_futures"]].notna().all(axis=1).sum()
                ),
                own_full_feature_valid=int(valids.sum()),
                first_full_feature_utc=str(f.loc[valids, "interval_start"].min()),
            )
        )
    first_stage_valid = ft.filter(regex="_valid$").all(axis=1)
    assert ft.filter(regex="_valid$").shape[1] == 9
    ft["original_common_valid"] = first_stage_valid
    ft.to_parquet(HERE / (asset + "_factors.parquet"), compression="zstd", index=False)
    sd = ft.loc[first_stage_valid, "time_utc"]
    result = dict(
        symbol=str(frame.contract.iloc[0]),
        rows=len(frame),
        from_utc=str(clock.min()),
        to_utc=str(clock.max()),
        common_observed=int(frame.joint_observed.sum()),
        common_valid=int(first_stage_valid.sum()),
        first_common=str(sd.min()),
        last_common=str(sd.max()),
        original_reference_model_initializations=len(initialization),
        stage_result=summary,
        source_sha256={str(f): hash_file(f) for f in sorted(set(original_sources))},
        inputs_sha256={
            str(f.name): hash_file(f) for f in inputs + [data / "window_sources.json"]
        },
        seven_method_scalar_validation_points=len(direct_examples),
        seven_method_audit=audit,
        edge_original_roll_exact=all(
            edge_audit[leg]["original_roll_recomputed_exact"]
            for leg in ("etf", "futures")
        ),
    )
    (HERE / (asset + "_preflight.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf8"
    )
    pd.DataFrame(summary).to_csv(HERE / (asset + "_counts.csv"), index=False)
    print(asset, "common valid", result["common_valid"], "of", len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", choices=["BTC", "ETH"])
    main(parser.parse_args().asset)
