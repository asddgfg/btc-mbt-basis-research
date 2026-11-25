"""Run all nine original liquidity candidates at three independently constructed signal clocks."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FREQUENCY = PROJECT / "outputs/frequency_research"
sys.path.insert(0, str(FREQUENCY))
import first_stage as frequency
import minute_liquidity
from first_stage import np, pd
from array_baseline import array_original_features
from long_chapter import (
    MODEL,
    common_clock,
    environment,
    put_json,
    sha,
    snapshots,
    write_frame,
)

PRICES = ("open", "high", "low", "close")


def physical_input(raw):
    """Map the paired BTC tape onto the original feature engine's input schema."""
    clock = raw.index.tz_convert("UTC").tz_localize(None)
    dates = raw.session_end_date.copy()
    # Closed and no-trade slots remain on the UTC clock; their date enters no fit.
    dates = dates.ffill().bfill()
    f = pd.DataFrame(
        dict(
            interval_start=clock,
            available_at=clock + pd.Timedelta(minutes=1),
            date=dates.to_numpy(),
            contract=raw.contract.astype("category").array,
            signal_segment_id=raw.signal_segment_id.to_numpy(),
            signal_session=dates.astype(str).astype("category").array,
            signal_offset=raw.signal_offset.to_numpy(),
            dividend_cash_cumulative=0.0,
            session_end_date=raw.session_end_date.to_numpy(),
            joint_tradable=raw.joint_tradable.to_numpy(bool),
        )
    )
    for leg, dst in (("spot", "etf"), ("future", "futures")):
        carry = raw[leg + "_carried"]
        valid = raw[leg + "_signal_close"].notna() & raw.trade_session
        f[dst + "_valid"] = valid.to_numpy()
        f[dst + "_carried"] = carry.to_numpy()
        for key in PRICES:
            f[dst + "_" + key] = (
                raw[leg + "_" + key]
                .mask(carry, raw[leg + "_signal_close"])
                .where(valid)
                .to_numpy()
            )
        f[dst + "_volume"] = raw[leg + "_volume"].mask(carry, 0).where(valid).to_numpy()
        off = raw.signal_offset if leg == "future" else 0.0
        f[dst + "_signal_close"] = (
            (raw[leg + "_signal_close"] + off).where(valid).to_numpy()
        )
    f["joint_observed"] = f.etf_valid & f.futures_valid
    return f


def coarse_bars(physical, n):
    """Aggregate minute observations into the requested signal intervals."""
    size = len(physical) // n * n
    p = physical.iloc[:size]
    c = p.iloc[::n].reset_index(drop=True).copy()
    c["available_at"] = c.interval_start + pd.Timedelta(minutes=n)
    c["observation_minutes"] = n

    def blocks(k):
        """Separate feature histories at contract-chain discontinuities."""
        return p[k].to_numpy().reshape(-1, n)

    same = (blocks("contract") == blocks("contract")[:, [-1]]).all(axis=1)
    same &= (blocks("date") == blocks("date")[:, [-1]]).all(axis=1)
    for leg in ("etf", "futures"):
        valid = blocks(leg + "_valid").all(axis=1) & same
        c[leg + "_valid"] = valid
        for key in (*PRICES, "volume"):
            a = blocks(leg + "_" + key)
            if key == "open":
                x = a[:, 0]
            elif key == "close":
                x = a[:, -1]
            elif key == "low":
                x = a.min(axis=1)
            elif key == "high":
                x = a.max(axis=1)
            else:
                x = a.sum(axis=1)
            c[leg + "_" + key] = np.where(valid, x, np.nan)
        c[leg + "_signal_close"] = np.where(
            valid, blocks(leg + "_signal_close")[:, -1], np.nan
        )
        c[leg + "_carried"] = blocks(leg + "_carried").any(axis=1)
    c["joint_observed"] = c.etf_valid & c.futures_valid
    c["joint_tradable"] = blocks("joint_tradable").all(axis=1)
    return c


def with_cached_liquidity(ctx, physical, liquidity):
    """Reuse liquidity estimates only for the corresponding physical input and frequency."""
    base, _ = ctx.native.original_features(
        SimpleNamespace(bars=lambda end: physical),
        ctx.p,
        str(physical.date.max().date()),
    )
    for leg in ("etf", "futures"):
        if not np.array_equal(
            base["liquidity_" + leg], liquidity["Roll_original_" + leg], equal_nan=True
        ):
            raise ValueError("Shared original Roll feature differs from source")
    for name in ctx.cases:
        if name == "Roll_original":
            yield name, base
        else:
            f = base.copy()
            for leg in ("etf", "futures"):
                f["liquidity_" + leg] = liquidity[name + "_" + leg].to_numpy()
            f, _ = ctx.native.price_values(f, name, "kalman")
            f = ctx.native.original_downstream(f, ctx.p)
            yield name, f
            del f


def run(market, out, start, end, mode):
    """Build and persist the nine liquidity candidates on the requested signal clock."""
    inputs = sorted(p for p in market.glob("*.parquet") if start <= p.stem <= end)
    if not inputs:
        raise FileNotFoundError(f"No source tape in {market}")
    raw = pd.concat([pd.read_parquet(p) for p in inputs]).sort_index()
    expected = pd.date_range(raw.index.min(), raw.index.max(), freq="min")
    if not raw.index.equals(expected):
        raise ValueError(
            "Need a contiguous physical UTC clock including closed minutes"
        )
    physical = physical_input(raw)
    ctx = environment()
    ctx.native.original_features = array_original_features(ctx.native)
    frequencies = (1, 5, 15)
    blocks = {
        n: (physical if n == 1 else coarse_bars(physical, n)) for n in frequencies
    }
    calculator = {flag: frequency.feature_transform(flag) for flag in (False, True)}
    common = {n: np.ones(len(blocks[n]), dtype=bool) for n in frequencies}
    dest = {n: out / (str(n) + "m") / "BTC" for n in frequencies}
    indices = {}
    for n, block in blocks.items():
        dest[n].mkdir(parents=True, exist_ok=True)
        cells = block.interval_start.dt.to_period("M").astype(str).to_numpy()
        indices[n] = {m: np.flatnonzero(cells == m) for m in sorted(set(cells))}
        identity = dict(
            frequency=n,
            source="Coinbase BTC-USD + individual CME MBT",
            start=start,
            end=end,
            feature_source_sha=sha(Path(__file__)),
            source_month_sha256={p.stem: sha(p) for p in inputs},
        )
        put_json(identity, dest[n] / "identity.json")
    # Publish the cheaper estimator block early for the independent improved study.
    if mode in ("all", "liquidity"):
        liquidity, checks = minute_liquidity.estimators(
            ctx, minute_liquidity.native_roll(ctx), physical
        )
        for n, block in blocks.items():
            sampled = liquidity.iloc[n - 1 :: n].reset_index(drop=True).copy()
            sampled["interval_start"] = block.interval_start
            sampled["session_end_date"] = block.session_end_date
            sampled["signal_segment_id"] = block.signal_segment_id
            for leg in ("etf", "futures"):
                sampled["log_" + leg] = np.log(
                    block[leg + "_close"].where(block[leg + "_close"].gt(0))
                )
            for m, ids in indices[n].items():
                write_frame(sampled.iloc[ids], dest[n] / m / "liquidity.parquet")
        if mode == "liquidity":
            return
    # Preserve per-frequency native price, wavelet and DDIVF recursions.
    models = (
        with_cached_liquidity(ctx, physical, liquidity)
        if mode == "all"
        else snapshots(ctx, physical)
    )
    for candidate, one in models:
        for n in frequencies:
            f = one
            if n != 1:
                coarse = blocks[n].copy(deep=False)
                for leg in ("etf", "futures"):
                    coarse["liquidity_" + leg] = (
                        one["liquidity_" + leg]
                        .iloc[n - 1 :: n]
                        .reset_index(drop=True)
                        .where(coarse.joint_observed)
                    )
                experiment = frequency.fd.FrequencyFeatures(
                    frequency.ProductFrequency(n)
                )
                f, _ = calculator[candidate != "Roll_original"](experiment, coarse)
                f["price_gap"] = f.etf_close * (f.high_frequency - f.prior_hf_mean)
            common[n] &= f.common_valid.to_numpy(bool)
            for month, ix in indices[n].items():
                target = dest[n] / month
                sample = f.iloc[ix]
                if candidate == "Roll_original":
                    fields = list(blocks[n].columns) + [
                        "etf_model_price",
                        "futures_model_price",
                        "log_etf",
                        "log_futures",
                        "etf_return",
                        "futures_return",
                    ]
                    write_frame(sample[fields], target / "market.parquet")
                candidate_rows = sample[
                    ["interval_start", *MODEL, "common_valid"]
                ].rename(columns={"common_valid": "native_common_valid"})
                write_frame(candidate_rows, target / (candidate + ".parquet"))
        print("computed", candidate, flush=True)
    for n, block in blocks.items():
        clock = common_clock(block.signal_segment_id, common[n])
        for m, ix in indices[n].items():
            target = dest[n] / m
            write_frame(
                pd.DataFrame(
                    dict(
                        interval_start=block.interval_start.iloc[ix].to_numpy(),
                        common_valid=common[n][ix],
                        hmm_clock_index=clock[ix],
                    )
                ),
                target / "common.parquet",
            )
            files = [
                "market.parquet",
                "common.parquet",
                *[x + ".parquet" for x in ctx.cases],
            ]
            put_json(
                dict(
                    asset="BTC",
                    frequency=n,
                    rows=len(ix),
                    cases=ctx.cases,
                    code_and_data=sha(dest[n] / "identity.json"),
                    files={f: sha(target / f) for f in files},
                ),
                target / "complete.json",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--market", type=Path, default=HERE / "engine/paired")
    p.add_argument("--out", type=Path, default=HERE / "engine/features")
    p.add_argument("--start", default="2024-11")
    p.add_argument("--end", default="2026-11")
    p.add_argument("--mode", choices=("all", "liquidity", "models"), default="all")
    a = p.parse_args()
    run(a.market, a.out, a.start, a.end, a.mode)
