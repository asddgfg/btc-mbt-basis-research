"""Compute the native nine liquidity estimators at 1m for sampling at each completed bar."""

import argparse
import ast
import gc
import inspect
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OLD = PROJECT / "outputs/native_candidates/original_liquidity"
sys.path.insert(0, str(OLD))
sys.dont_write_bytecode = True
from isolated_launch import isolate

isolate()
from long_chapter import environment, np, pd, REF, sha
import minute_inputs
import signal_marks

BAR_ROOT = Path(os.environ.get("FIDELITY_BARS", PROJECT / "work/fidelity/basis/bars"))
OUTPUT = PROJECT / "work/fidelity/prior_minute/minute_liquidity"
LEGS = ("etf", "futures")


def native_roll(ctx):
    """Compile the reference liquidity builder up through its original Roll estimator."""
    legacy = ctx.native.module("liquidity_only_reference", ctx.native.LEGACY)
    tree = ast.parse(inspect.getsource(legacy.build))
    function = tree.body[0]
    positions = [
        i
        for i, node in enumerate(function.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "xcols"
    ]
    assert len(positions) == 1 and positions[0] > 5, "Source layout changed"
    function.body = function.body[: positions[0]] + [
        ast.Return(value=ast.Name(id="f", ctx=ast.Load()))
    ]
    namespace = dict(legacy.__dict__)
    exec(
        compile(
            ast.fix_missing_locations(tree),
            str(ctx.native.LEGACY) + "::through_Roll",
            "exec",
        ),
        namespace,
    )
    return namespace["build"]


def estimators(ctx, roll, bars):
    """Calculate the registered one-minute liquidity estimates on the shared two-leg
    market clock.
    """
    base = roll(bars)
    # This is an output-only reference mask. Neither of EDGE's raw leg estimates uses it.
    edge_uses = [
        l.strip()
        for l in inspect.getsource(ctx.edge.build).splitlines()
        if "common_valid" in l
    ]
    assert edge_uses == [
        'out["original_common_valid"] = f.common_valid.to_numpy(bool)',
        'out["common_edge_valid"] = out.original_common_valid & out.edge_valid',
    ]
    base["common_valid"] = False
    print("computing 7 signed OHLC estimates", len(bars), flush=True)
    seven, seven_audit, _ = ctx.seven(base, REF)
    print("computing EDGE with native Roll cross-check", len(bars), flush=True)
    edge, edge_audit, details = ctx.edge.build(base)
    del details
    result = {"interval_start": base.interval_start.to_numpy()}
    for case in ctx.cases:
        for leg in LEGS:
            if case == "Roll_original":
                value = base["liquidity_" + leg]
            elif case == "EDGE":
                value = edge["hmm_edge_" + leg]
            else:
                value = seven[case + "_" + leg]
            result[case + "_" + leg] = value.to_numpy(dtype="float64")
    return pd.DataFrame(result), {
        "seven_checks": seven_audit["checks"],
        "edge_roll_exact": {
            k: edge_audit[k]["original_roll_recomputed_exact"] for k in LEGS
        },
    }


def put_json(path, value):
    """Write the JSON artifacts for minute liquidity."""
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def run(ctx, roll, source, asset, through, output, bar_root):
    """Compute the native nine liquidity estimators at 1m for sampling at each completed bar."""
    folder = output / asset
    folder.mkdir(parents=True, exist_ok=True)
    dates = [str(x) for x in pd.period_range("2023-01", through, freq="M")]
    inputs = {m: sha(bar_root / "1m/pairs" / asset / (m + ".parquet")) for m in dates}
    verified = []
    for i, m in enumerate(dates):
        p = folder / (m + ".parquet")
        j = folder / (m + ".json")
        if j.is_file():
            r = json.loads(j.read_text("utf8"))
            if (
                r["sha256"] != sha(p)
                or r["source_sha256"] != source
                or r["inputs_until_month_sha256"]
                != {k: inputs[k] for k in dates[: i + 1]}
            ):
                raise ValueError(f"Changed registered sources/data {j}")
            verified.append(m)
    if len(verified) == len(dates):
        return
    print("reading continuous native prefix", asset, dates[0], dates[-1], flush=True)
    frames = [minute_inputs.read_features(bar_root, asset, m) for m in dates]
    bars = pd.concat(frames, ignore_index=True)
    del frames
    bars["contract"] = bars.contract.astype("category")
    bars["signal_session"] = bars.signal_session.astype("category")
    assert bars.interval_start.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()
    if not verified:
        adjacent = (
            bars.joint_observed
            & bars.joint_observed.shift(fill_value=False)
            & bars.contract.eq(bars.contract.shift())
            & bars.signal_segment_id.eq(bars.signal_segment_id.shift())
        )
        triplets = np.flatnonzero(adjacent & adjacent.shift(fill_value=False))
        cut = int(triplets[min(4999, len(triplets) * 2 // 3)]) + 1
        assert 1200 < cut < len(bars)
        prefix, _ = estimators(ctx, roll, bars.iloc[:cut])
    result, audit = estimators(ctx, roll, bars)
    if not verified:
        pd.testing.assert_frame_equal(prefix, result.iloc[:cut], check_exact=True)
    for i, month in enumerate(dates):
        start, stop = (
            pd.Period(month, "M").start_time,
            (pd.Period(month, "M") + 1).start_time,
        )
        part = result.iloc[
            result.interval_start.searchsorted(
                start
            ) : result.interval_start.searchsorted(stop)
        ].reset_index(drop=True)
        p = folder / (month + ".parquet")
        if month in verified:
            pd.testing.assert_frame_equal(part, pd.read_parquet(p), check_exact=True)
            continue
        temp = p.with_suffix(".tmp.parquet")
        part.to_parquet(temp, index=False, compression="zstd")
        os.replace(temp, p)
        put_json(
            p.with_suffix(".json"),
            {
                "asset": asset,
                "month": month,
                "rows": len(part),
                "sha256": sha(p),
                "source_sha256": source,
                "inputs_until_month_sha256": {k: inputs[k] for k in dates[: i + 1]},
                "history_start": dates[0],
                "signal_source": "trade or immediate prior minute's actual same-contract/same-segment final trade; signal only",
                "causality_check": "all 18 minute leg estimates exactly match independent shorter prefix",
                "prefix_rows_verified": cut
                if not verified
                else sum(
                    len(
                        pd.date_range(
                            m,
                            (pd.Period(m, "M") + 1).start_time,
                            inclusive="left",
                            freq="min",
                        )
                    )
                    for m in verified
                ),
                "native_checks": audit,
                "edge_common_valid": "output-only reference mask ignored; the two native leg estimates are used",
            },
        )
        print("published", asset, month, len(part), flush=True)
    gc.collect()


def main():
    """Compute the native nine liquidity estimators at 1m for sampling at each completed bar."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets", nargs="+", choices=["BTC", "ETH"], default=["BTC", "ETH"]
    )
    parser.add_argument("--through", default="2024-12")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bar-root", type=Path, default=BAR_ROOT)
    args = parser.parse_args()
    ctx = environment()
    roll = native_roll(ctx)
    sources = set(ctx.native.sources()) | {
        Path(__file__),
        Path(minute_inputs.__file__),
        Path(signal_marks.__file__),
        OLD / "preflight.py",
        OLD / "cme_preflight.py",
        OLD / "long_chapter.py",
        PROJECT / "work/fidelity/basis/build_bars.py",
    }
    sources.update((REF / "experiments/hmm_edge/vendor/bidask").glob("*.py"))
    source = {str(path): sha(path) for path in sorted(sources)}
    for month in dict.fromkeys(["2023-01", args.through]):
        for asset in args.assets:
            run(ctx, roll, source, asset, month, args.output, args.bar_root)


if __name__ == "__main__":
    main()
