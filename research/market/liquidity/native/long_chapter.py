"""Build and read monthly Binance dated-pair features for the original nine-method comparison."""

import argparse
import ctypes
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

from cme_preflight import adapted_prefix_check
from preflight import HERE, REF, components, deployer, load, pd, np, protocol_path

LINEAR = HERE.parent / "linear"
MODEL = [
    "liquidity_etf",
    "liquidity_futures",
    "prediction",
    "innovation",
    "beta_coefficient",
    "innovation_variance",
    "price_hedge_ratio",
    "beta_prior",
    "high_frequency",
    "prior_hf_mean",
    "forecast_sigma",
    "z_score",
    "price_gap",
    "rho",
    "alpha",
    "fess",
]
OHLC = ["open", "high", "low", "close"]


def sha(path):
    """Compute the SHA-256 fingerprint of the source bytes for provenance checks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment():
    # Both NumPy and the original modules respect the thread/cache configuration in preflight.
    """Load the registered feature engines, liquidity estimators and reference protocol
    into one context.
    """
    native = load("long_native_chapter", deployer / "selected_strategy/features.py")
    chapter = REF / "experiments/liquidity_methods/inputs/unfixed_source"
    load("estimators", chapter / "estimators.py")
    seven = load("long_frozen_liquidity", chapter / "features.py")
    edge = load("long_frozen_edge", REF / "experiments/hmm_edge/build_edge_features.py")
    cfg = json.loads((components / "config.json").read_text(encoding="utf-8-sig"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    return SimpleNamespace(
        native=native,
        seven=adapted_prefix_check(seven),
        edge=edge,
        p=protocol,
        cases=cfg["candidate_ids"]["liquidity"],
    )


def normalize(month):
    """Only actually traded spot and future minutes enter the joint feature clock."""
    clock = month.index.tz_convert("UTC").tz_localize(None)
    assert np.all(np.diff(clock.as_unit("ns").asi8) == 60_000_000_000)
    data = pd.DataFrame(
        {
            "interval_start": clock,
            "available_at": clock + pd.Timedelta(minutes=1),
            "date": clock.normalize(),
            "contract": month.symbol.astype("category").array,
            "signal_segment_id": month.signal_segment_id.to_numpy(),
            "signal_session": "UTC",
            "dividend_cash_cumulative": 0.0,
        }
    )
    for src, target in (("spot", "etf"), ("future", "futures")):
        valid = month[src + "_traded"].eq(True).to_numpy()
        data[target + "_valid"] = valid
        for field in OHLC + ["volume", "quote_volume", "trades"]:
            source = month[src + "_" + field]
            name = target + "_" + ("amount" if field == "quote_volume" else field)
            data[name] = source.where(valid).to_numpy()
        signal = month.signal_future_close if src == "future" else month.spot_close
        data[target + "_signal_close"] = signal.where(valid).to_numpy()
        data[target + "_vwap"] = data[target + "_amount"] / data[target + "_volume"]
    data["joint_observed"] = data.etf_valid & data.futures_valid
    assert np.array_equal(data.joint_observed, month.joint_tradable)
    assert pd.DatetimeIndex(data.available_at).equals(
        pd.DatetimeIndex(month.available_at).tz_convert("UTC").tz_localize(None)
    )
    return data


def snapshots(ctx, bars):
    """Yield full-precision per-case Series, retaining one complete price-model history at a time."""
    base, _ = ctx.native.original_features(
        SimpleNamespace(bars=lambda end: bars), ctx.p, str(bars.date.max().date())
    )
    seven, _, _ = ctx.seven(base, REF)
    edge, _, detail = ctx.edge.build(base)
    del detail
    for case in ctx.cases:
        if case == "Roll_original":
            f = base
        else:
            f = base.copy()
            for leg in ("etf", "futures"):
                f["liquidity_" + leg] = (
                    edge["hmm_edge_" + leg]
                    if case == "EDGE"
                    else seven[case + "_" + leg]
                ).to_numpy()
            f, _ = ctx.native.price_values(f, case, "kalman")
            f = ctx.native.original_downstream(f, ctx.p)
        yield case, f
        del f


def guarded(ctx, dest):
    """Check available space before writing a month of feature and liquidity outputs."""
    free = ctx.native.disk()  # Original common.py calls disk_usage and stops below exactly 5,000,000,000 bytes.
    dest_free = shutil.disk_usage(dest).free
    if dest_free < 5_000_000_000:
        raise RuntimeError(
            f"Output volume has {dest_free:,} bytes free; original floor is 5,000,000,000."
        )
    return free


def ram_available():
    """Report available physical memory using the Windows memory-status API when supported."""
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    class MemoryStatus(ctypes.Structure):
        """Mirror the Windows memory-status structure used to query available physical memory."""

        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (k, ctypes.c_uint64)
            for k in (
                "total_physical",
                "available_physical",
                "total_page",
                "available_page",
                "total_virtual",
                "available_virtual",
                "extended",
            )
        ]

    state = MemoryStatus()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise ctypes.WinError()
    return state.available_physical


def write_frame(frame, path):
    """Write the Parquet artifacts for long chapter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".pending.parquet")
    frame.to_parquet(part, index=False, compression="zstd")
    os.replace(part, path)


def put_json(data, path):
    """Write the JSON artifacts for long chapter."""
    part = path.with_suffix(".pending.json")
    part.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    os.replace(part, path)


def past_prefix(ctx, bars):
    """Restrict the source history to the cutoff available to this decision."""
    adjacent = (
        bars.joint_observed
        & bars.joint_observed.shift(fill_value=False)
        & bars.contract.eq(bars.contract.shift())
        & bars.signal_segment_id.eq(bars.signal_segment_id.shift())
    )
    updates = np.flatnonzero((adjacent & adjacent.shift(fill_value=False)).to_numpy())
    if len(updates) < 1500:
        raise ValueError(
            "Prefix needs at least 1,500 genuine consecutive price-change pairs to check the 1,200-update window."
        )
    cut = int(updates[min(5499, int(len(updates) * 0.8))]) + 1
    assert 1200 < cut < len(bars)
    fields = MODEL + ["common_valid", "etf_return", "futures_return", "hmm_clock_index"]
    prefix = {
        case: f[fields].copy() for case, f in snapshots(ctx, bars.iloc[:cut].copy())
    }
    return cut, fields, prefix


def month_range(first, last):
    """Derive the monthly windows covered by the requested interval."""
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def common_clock(segments, common):
    """Match selected_strategy/features.py::build after all nine native masks have been intersected."""
    return common.cumsum() + 2 * segments.ne(segments.shift()).cumsum().to_numpy()


def build(asset, first, emit_from, end, data_root, output, batch_months):
    """Compute and store all registered liquidity candidates over ordered monthly batches."""
    reader = load("original_month_archive", HERE.parent / "linear/monthly_bars.py")
    ctx = environment()
    output = Path(output)
    existing = next(p for p in [output, *output.parents] if p.exists())
    guarded(ctx, existing)
    assert pd.Period(first, "M") <= pd.Period(emit_from, "M") <= pd.Period(end, "M")
    verified = [
        data_root / f
        for f in (
            "verified_archives.json",
            "daily_mapping.csv",
            "roll_bridges.csv",
            "monthly_archives.csv",
        )
    ]
    src = set(ctx.native.sources()) | {
        protocol_path,
        components / "config.json",
        deployer / "runtime.py",
        deployer / "common.py",
        REF / "config.active.json",
        Path(__file__),
        HERE / "preflight.py",
        HERE / "cme_preflight.py",
        HERE.parent / "linear/monthly_bars.py",
    }
    src.update((REF / "experiments/hmm_edge/vendor/bidask").glob("*.py"))
    identity = dict(
        asset=asset,
        history_start=first,
        source_sha256={str(p): sha(p) for p in sorted(src)},
        archive_receipts={p.name: sha(p) for p in verified},
        observations="both legs traded; UTC; no price fill",
    )
    out = output / asset
    out.mkdir(parents=True, exist_ok=True)
    registered = out / "identity.json"
    if (
        registered.exists()
        and json.loads(registered.read_text(encoding="utf8")) != identity
    ):
        raise ValueError(
            "Source, mapping or history origin changed: select a new output directory."
        )
    put_json(identity, registered)
    archive = reader.Archive(data_root)
    emit = month_range(emit_from, end)
    batch_months = batch_months or len(emit)
    if batch_months < 1:
        raise ValueError("batch-months must be positive")
    for i in range(0, len(emit), batch_months):
        selected = emit[i : i + batch_months]
        pending = []
        for month in selected:
            receipt = out / month / "complete.json"
            if receipt.exists():
                rec = json.loads(receipt.read_text("utf8"))
                if all(
                    sha(receipt.parent / name) == digest
                    for name, digest in rec["files"].items()
                ):
                    continue
                raise RuntimeError(
                    f"Existing completed partition failed verification: {receipt}"
                )
            pending.append(month)
        if not pending:
            continue
        history = month_range(first, pending[-1])
        print(
            "Continuous native evaluation",
            asset,
            history[0],
            history[-1],
            "available RAM",
            ram_available(),
            "disk",
            guarded(ctx, out),
            flush=True,
        )
        bars = pd.concat(
            (normalize(archive.selected_month(asset, month)) for month in history),
            ignore_index=True,
        )
        bars["contract"] = bars.contract.astype("category")
        bars["signal_session"] = bars.signal_session.astype("category")
        assert np.all(
            np.diff(pd.DatetimeIndex(bars.interval_start).as_unit("ns").asi8)
            == 60_000_000_000
        )
        cut, checked, prefix = past_prefix(ctx, bars)
        month_at = bars.interval_start.dt.to_period("M")
        ranges = {}
        for month in pending:
            ix = np.flatnonzero(month_at.eq(pd.Period(month, "M")))
            assert len(ix) and ix[-1] - ix[0] + 1 == len(ix)
            ranges[month] = slice(int(ix[0]), int(ix[-1]) + 1)
        common = np.ones(len(bars), dtype=bool)
        for case, f in snapshots(ctx, bars):
            pd.testing.assert_frame_equal(
                prefix.pop(case), f[checked].iloc[:cut], check_exact=True
            )
            common &= f.common_valid.to_numpy(bool)
            for month, ix in ranges.items():
                guarded(ctx, out)
                folder = out / month
                if case == "Roll_original":
                    shared = list(bars.columns) + [
                        "etf_model_price",
                        "futures_model_price",
                        "log_etf",
                        "log_futures",
                        "etf_return",
                        "futures_return",
                    ]
                    write_frame(f.iloc[ix][shared], folder / "market.parquet")
                features = f.iloc[ix][
                    ["interval_start"] + MODEL + ["common_valid"]
                ].rename(columns={"common_valid": "native_common_valid"})
                write_frame(features, folder / (case + ".parquet"))
            print(
                asset,
                case,
                "computed",
                int(f.common_valid.sum()),
                "available RAM",
                ram_available(),
                flush=True,
            )
            del f
        clock = common_clock(bars.signal_segment_id, common)
        for month, ix in ranges.items():
            folder = out / month
            guarded(ctx, out)
            mask = pd.DataFrame(
                dict(
                    interval_start=bars.interval_start.iloc[ix].to_numpy(),
                    common_valid=common[ix],
                    hmm_clock_index=clock[ix],
                )
            )
            write_frame(mask, folder / "common.parquet")
            files = ["market.parquet", "common.parquet"] + [
                case + ".parquet" for case in ctx.cases
            ]
            put_json(
                dict(
                    asset=asset,
                    month=month,
                    history_start=first,
                    code_and_data=sha(registered),
                    prefix_rows=cut,
                    prefix_match="all source features in all nine candidates, bitwise including mask",
                    rows=len(mask),
                    common_valid=int(mask.common_valid.sum()),
                    cases=ctx.cases,
                    files={name: sha(folder / name) for name in files},
                ),
                folder / "complete.json",
            )
        del bars, prefix, common, clock
        gc.collect()


def read_candidate(output, asset, month, case):
    """Load a single month with a stage-wide validity mask and absolute common HMM clock."""
    folder = Path(output) / asset / month
    receipt = json.loads((folder / "complete.json").read_text(encoding="utf8"))
    if case not in receipt["cases"]:
        raise ValueError(case)
    if sha(folder.parent / "identity.json") != receipt["code_and_data"]:
        raise ValueError("Feature identity mismatch")
    tables = []
    for name in ("market", case, "common"):
        p = folder / (name + ".parquet")
        if sha(p) != receipt["files"][p.name]:
            raise ValueError(f"Part checksum mismatch: {p}")
        tables.append(
            pd.read_parquet(p).set_index("interval_start", verify_integrity=True)
        )
    assert all(tables[0].index.equals(t.index) for t in tables[1:])
    return pd.concat(tables, axis=1).reset_index()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("asset", choices=["BTC", "ETH"])
    cli.add_argument("--history-start", default="2023-01")
    cli.add_argument("--emit-from", default="2023-01")
    cli.add_argument("--end", required=True)
    cli.add_argument(
        "--batch-months",
        type=int,
        help="Each batch replays the entire continuously anchored past; default one pass.",
    )
    cli.add_argument("--data-root", type=Path, default=LINEAR)
    cli.add_argument("--output", type=Path, default=HERE / "long")
    args = cli.parse_args()
    build(
        args.asset,
        args.history_start,
        args.emit_from,
        args.end,
        args.data_root,
        args.output,
        args.batch_months,
    )
