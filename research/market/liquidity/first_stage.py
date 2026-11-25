"""Run the source liquidity chapter on a product's own 1, 5 or 15 minute bars."""

import argparse
import gc
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "native_candidates"
ADAPTER = BASE / "original_liquidity"
sys.path.insert(0, str(ADAPTER))
from isolated_launch import isolate

isolate()
import long_chapter as original
import numpy as np
import pandas as pd
from experiments import frequency_data as fd
import signal_marks


class ProductFrequency(fd.FrequencySettings):
    """Describe a supported aggregated signal-bar frequency for the first chapter."""

    def __post_init__(self):
        """Reject frequencies outside the registered five- and fifteen-minute aggregate cases."""
        if self.minutes not in (5, 15):
            raise ValueError("Use the original product runner for 1 minute")


def feature_transform(active):
    # Keep the frequency experiment's numerical calculations intact. Read the
    # same cells from dense arrays to avoid allocating a pandas Series per bar.
    """Bind the original frequency feature transformation to the registered product inputs."""
    fn = fd.FrequencyFeatures.transform
    code = inspect.getsource(fn)
    import textwrap

    code = textwrap.dedent(code)
    pairs = [
        (
            "for i in np.flatnonzero(valid):",
            """xs=f[xcols].to_numpy(float)
    ys=f.log_etf.to_numpy(float)
    seg=f.signal_segment_id.to_numpy()
    for i in np.flatnonzero(valid):""",
        ),
        ("row=f.iloc[i]", "event_time=f.available_at.iat[i]"),
        ("if row.signal_segment_id!=segment:", "if seg[i]!=segment:"),
        ("segment=row.signal_segment_id", "segment=seg[i]"),
        ("x=row[xcols].to_numpy(float);y=float(row.log_etf)", "x=xs[i];y=ys[i]"),
        ("row.available_at,error", "event_time,error"),
        ("str(row.available_at)", "str(event_time)"),
        (
            "model.q=np.eye(len(model.theta))*model.r*1e-4*row.observation_minutes",
            "delegate=getattr(model,'delegate',model)\n            delegate.q=np.eye(len(delegate.theta))*delegate.r*1e-4*settings.minutes",
        ),
    ]
    for old, new in pairs:
        if code.count(old) != 1:
            raise ValueError(f"Frequency implementation changed: {old}")
        code = code.replace(old, new)
    env = fn.__globals__.copy()
    if active:
        mod = original.load(
            "frequency_active_liquidity",
            original.REF / "experiments/liquidity_methods/robust_equilibrium.py",
        )
        env["KalmanRegression"] = mod.ActiveLiquidityKalman
    exec(compile(code, str(fd.__file__) + "::product", "exec"), env)
    return env["transform"]


def observations(bars, minutes):
    """Convert aggregate bars to the native feature schema at their exact completion timestamps."""
    clock = bars.index.tz_convert("UTC").tz_localize(None)
    actual_close = (
        pd.DatetimeIndex(bars.available_at).tz_convert("UTC").tz_localize(None)
    )
    assert actual_close.equals(clock + pd.Timedelta(minutes=minutes))
    assert (clock.minute % minutes == 0).all()
    frame = pd.DataFrame(
        dict(
            interval_start=clock,
            available_at=actual_close,
            date=clock.normalize(),
            contract=bars.symbol.astype("category").array,
            signal_segment_id=bars.signal_segment_id.to_numpy(),
            signal_session="UTC",
            dividend_cash_cumulative=0.0,
        )
    )
    for src, dst in (("spot", "etf"), ("future", "futures")):
        valid = bars[src + "_traded"].eq(True).to_numpy(bool)
        frame[dst + "_valid"] = valid
        for field in (
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
        ):
            frame[dst + "_" + ("amount" if field == "quote_volume" else field)] = (
                bars[src + "_" + field].where(valid).to_numpy()
            )
        px = bars.signal_future_close if src == "future" else bars.spot_close
        frame[dst + "_signal_close"] = px.where(valid).to_numpy()
        frame[dst + "_vwap"] = frame[dst + "_amount"] / frame[dst + "_volume"]
    frame["joint_observed"] = frame.etf_valid & frame.futures_valid
    return frame


def signal_observations(bars, one, minutes):
    """Add prior-minute reference prices and count carried observations within each
    aggregate bar.
    """
    frame = observations(bars, minutes)
    if not bars.index.equals(one.index[::minutes]):
        raise ValueError("Coarse bins and source minutes do not start together")
    for leg, legacy in (("spot", "etf"), ("future", "futures")):
        valid = (
            one[leg + "_signal_valid"].to_numpy(bool).reshape(-1, minutes).all(axis=1)
        )
        carried = one[leg + "_carried"].to_numpy(bool).reshape(-1, minutes)
        frame[legacy + "_valid"] = valid
        frame[leg + "_carried"] = carried[:, -1]
        frame[leg + "_carried_minutes"] = carried.sum(axis=1).astype("int8")
        for field in ("open", "high", "low", "close"):
            price = one[leg + "_signal_" + field].to_numpy(float).reshape(-1, minutes)
            if field == "open":
                observed = price[:, 0]
            elif field == "close":
                observed = price[:, -1]
            elif field == "high":
                observed = price.max(axis=1)
            else:
                observed = price.min(axis=1)
            frame[legacy + "_" + field] = np.where(valid, observed, np.nan)
        for field, name in (
            ("volume", "volume"),
            ("quote_volume", "amount"),
            ("trades", "trades"),
        ):
            frame[legacy + "_" + name] = bars[leg + "_" + field].to_numpy()
        frame[legacy + "_vwap"] = frame[legacy + "_amount"] / frame[
            legacy + "_volume"
        ].where(frame[legacy + "_volume"] > 0)
    frame["joint_observed"] = frame.etf_valid & frame.futures_valid
    frame["etf_signal_close"] = frame.etf_close.where(frame.joint_observed)
    frame["futures_signal_close"] = np.where(
        frame.joint_observed,
        one.signal_future_reference.to_numpy()[minutes - 1 :: minutes],
        np.nan,
    )
    return frame


def build(asset, minutes, first, end, out, bar_root, liquidity_root):
    """Compute the first-stage liquidity candidates and publish frequency-specific
    monthly features.
    """
    months = original.month_range(first, end)
    dest = out / asset
    dest.mkdir(parents=True, exist_ok=True)
    ctx = original.environment()
    files = [
        bar_root / f"{minutes}m" / "pairs" / asset / (m + ".parquet") for m in months
    ]
    if not all(p.is_file() for p in files):
        raise FileNotFoundError(next(p for p in files if not p.is_file()))
    # Keep identity immutable when the OOS extension replays the longer prefix.
    sources = set(ctx.native.sources()) | {
        Path(__file__),
        Path(signal_marks.__file__),
        Path(fd.__file__),
        Path(original.__file__),
        original.protocol_path,
        original.components / "config.json",
    }
    identity = dict(
        asset=asset,
        frequency_minutes=minutes,
        history_start=first,
        signal_price="prior_minute",
        sources={str(p): original.sha(p) for p in sorted(sources)},
    )
    identpath = dest / "identity.json"
    if (
        identpath.exists()
        and json.loads(identpath.read_text(encoding="utf8")) != identity
    ):
        raise ValueError("Input code differs from the registered run")
    original.put_json(identity, identpath)
    new_months = []
    for m, p in zip(months, files):
        receipt = dest / m / "complete.json"
        if receipt.exists():
            old = json.loads(receipt.read_text(encoding="utf8"))
            assert old["bar_sha256"] == original.sha(p) and old[
                "code_and_data"
            ] == original.sha(identpath)
            assert old["minute_liquidity_sha256"] == original.sha(
                liquidity_root / asset / (m + ".parquet")
            )
            assert old["minute_bars_sha256"] == original.sha(
                bar_root / "1m" / "pairs" / asset / (m + ".parquet")
            )
            assert all(
                original.sha(dest / m / name) == v for name, v in old["files"].items()
            )
        else:
            new_months.append(m)
    if not new_months:
        return
    mapping = pd.read_csv(
        BASE / "linear/daily_mapping.csv", float_precision="round_trip"
    )
    mapping = mapping.loc[mapping.asset.eq(asset)].set_index("date")
    physical_parts = []
    liq_parts = []
    for m, p in zip(months, files):
        source = liquidity_root / asset / (m + ".parquet")
        receipt = json.loads(source.with_suffix(".json").read_text(encoding="utf8"))
        if original.sha(source) != receipt["sha256"]:
            raise ValueError(f"Unverified minute liquidity {source}")
        one = signal_marks.read_minutes(bar_root, asset, m)
        source_liq = pd.read_parquet(source).set_index("interval_start")
        if not source_liq.index.equals(one.index.tz_convert("UTC").tz_localize(None)):
            raise ValueError("Liquidity and underlying minute clocks disagree")
        liq_parts.append(source_liq.iloc[minutes - 1 :: minutes].reset_index(drop=True))
        coarse = signal_observations(pd.read_parquet(p), one, minutes)
        for col in ("symbol", "signal_segment_id"):
            values = one[col].to_numpy().reshape(-1, minutes)
            if not np.all(values == values[:, [-1]]):
                raise ValueError(
                    "UTC bar straddles a physical contract or model segment"
                )
        good = (
            one.joint_signal_observed.eq(True)
            .to_numpy()
            .reshape(-1, minutes)
            .all(axis=1)
        )
        np.testing.assert_array_equal(coarse.joint_observed.to_numpy(), good)
        coarse["signal_offset"] = mapping.signal_offset.reindex(
            coarse.date.dt.strftime("%Y-%m-%d")
        ).to_numpy()
        if coarse.signal_offset.isna().any():
            raise ValueError("Missing recorded contract adjustment")
        coarse["observation_minutes"] = minutes
        physical_parts.append(coarse)
    physical = pd.concat(physical_parts, ignore_index=True)
    minute_liq = pd.concat(liq_parts, ignore_index=True)
    physical["contract"] = physical.contract.astype("category")
    physical["signal_session"] = physical.signal_session.astype("category")
    ts = pd.DatetimeIndex(physical.interval_start)
    assert np.all(np.diff(ts.as_unit("ns").asi8) == minutes * 60_000_000_000)
    settings = ProductFrequency(minutes)
    experiment = fd.FrequencyFeatures(settings)
    transforms = {False: feature_transform(False), True: feature_transform(True)}
    cut = min(len(physical) // 2, settings.window * 8)
    market_cols = list(physical.columns) + [
        "etf_model_price",
        "futures_model_price",
        "log_etf",
        "log_futures",
        "etf_return",
        "futures_return",
    ]
    common = np.ones(len(physical), dtype=bool)
    inds = {
        m: np.flatnonzero(ts.to_period("M") == pd.Period(m, "M")) for m in new_months
    }
    print("NATIVE", asset, minutes, len(physical), "bars", first, end, flush=True)
    for case in ctx.cases:
        data = physical.copy(deep=False)
        for leg in ("etf", "futures"):
            data["liquidity_" + leg] = minute_liq[case + "_" + leg].where(
                physical.joint_observed
            )
        calc = transforms[case != "Roll_original"]
        f, _ = calc(experiment, data)
        check, _ = (
            experiment.transform(data.iloc[:cut])
            if case == "Roll_original"
            else calc(experiment, data.iloc[:cut])
        )
        fields = [
            "common_valid",
            "beta_prior",
            "high_frequency",
            "forecast_sigma",
            "z_score",
            "etf_return",
            "futures_return",
        ]
        pd.testing.assert_frame_equal(
            check[fields], f[fields].iloc[:cut], check_exact=True
        )
        f["price_gap"] = f.etf_close * (f.high_frequency - f.prior_hf_mean)
        assert np.array_equal(
            f.available_at.to_numpy(), physical.available_at.to_numpy()
        )
        f = f.assign(interval_start=physical.interval_start)
        common &= f.common_valid.to_numpy(bool)
        for m, idx in inds.items():
            block = f.iloc[idx]
            if case == "Roll_original":
                original.write_frame(block[market_cols], dest / m / "market.parquet")
            original.write_frame(
                block[["interval_start", *original.MODEL, "common_valid"]].rename(
                    columns={"common_valid": "native_common_valid"}
                ),
                dest / m / (case + ".parquet"),
            )
        print("FEATURE", asset, minutes, case, int(f.common_valid.sum()), flush=True)
        del f
        gc.collect()
    count = original.common_clock(physical.signal_segment_id, common)
    for m, idx in inds.items():
        folder = dest / m
        original.write_frame(
            pd.DataFrame(
                dict(
                    interval_start=ts[idx],
                    common_valid=common[idx],
                    hmm_clock_index=count[idx],
                )
            ),
            folder / "common.parquet",
        )
        names = [
            "market.parquet",
            "common.parquet",
            *[c + ".parquet" for c in ctx.cases],
        ]
        original.put_json(
            dict(
                asset=asset,
                frequency_minutes=minutes,
                month=m,
                cases=ctx.cases,
                code_and_data=original.sha(identpath),
                rows=len(idx),
                common_valid=int(common[idx].sum()),
                prefix_rows=cut,
                bar_sha256=original.sha(files[months.index(m)]),
                minute_liquidity_sha256=original.sha(
                    liquidity_root / asset / (m + ".parquet")
                ),
                minute_bars_sha256=original.sha(
                    bar_root / "1m" / "pairs" / asset / (m + ".parquet")
                ),
                files={name: original.sha(folder / name) for name in names},
            ),
            folder / "complete.json",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", choices=("BTC", "ETH"))
    p.add_argument("minutes", type=int, choices=(5, 15))
    p.add_argument("--start", default="2023-01")
    p.add_argument("--end", default="2024-12")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bars", type=Path, required=True)
    p.add_argument(
        "--liquidity",
        type=Path,
        default=Path("work/fidelity/prior_minute/minute_liquidity"),
    )
    a = p.parse_args()
    build(a.asset, a.minutes, a.start, a.end, a.out, a.bars, a.liquidity)
