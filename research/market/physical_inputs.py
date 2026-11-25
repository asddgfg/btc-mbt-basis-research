"""Official CME session clock, raw minute marks, and prior BTC OHL reference hedge."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BTC = HERE.parent / "btc_mbt_2025_2026"
NATIVE = BTC / "engine_r216"
sys.path.insert(0, str(BTC / "dynamic_code"))
import dynamic_forecast as fc
from dynamic_forecast import np, pd

STOP = pd.Timestamp("2026-11-20 21:00")
ROT = BTC / "improved_pdf_retest/stage2/roll_until_return"


def source_inputs():
    """Align native liquidity intervals with raw contract minutes and roll-adjusted signals."""
    parts = []
    grid = []
    fields = [
        "interval_start",
        "session_end_date",
        "signal_segment_id",
        "OHL_etf",
        "OHL_futures",
        "Roll_original_etf",
        "Roll_original_futures",
        "log_etf",
        "log_futures",
    ]
    price_fields = [
        "session_end_date",
        "signal_segment_id",
        "contract",
        "trade_session",
        "signal_offset",
        "spot_open",
        "spot_close",
        "spot_volume",
        "future_open",
        "future_close",
        "future_volume",
    ]
    for p in sorted((NATIVE / "paired").glob("*.parquet")):
        g = pd.read_parquet(p, columns=price_fields)
        assert g.index.is_unique and g.index.is_monotonic_increasing
        g.index = g.index.tz_convert("UTC").tz_localize(None)
        liquidity = pd.read_parquet(
            NATIVE / "features/1m/BTC" / p.stem / "liquidity.parquet", columns=fields
        ).reset_index(drop=True)
        liquidity["interval_start"] = pd.to_datetime(
            liquidity.interval_start, utc=True
        ).dt.tz_localize(None)
        selected = g.reindex(liquidity.interval_start)
        assert selected.trade_session.notna().all()
        liquidity["future_log"] = liquidity.log_futures
        liquidity["contract"] = selected.contract.to_numpy()
        liquidity["date"] = pd.to_datetime(liquidity.session_end_date)
        adjusted = np.exp(liquidity.log_futures) + selected.signal_offset.to_numpy()
        liquidity["log_futures"] = np.log(adjusted.where(adjusted > 0))
        liquidity["joint_observed"] = (
            liquidity.log_etf.notna() & liquidity.future_log.notna()
        )
        parts.append(liquidity[liquidity.date.notna()])
        grid.append(g)
    feat = pd.concat(parts, ignore_index=True)
    paired = pd.concat(grid)
    assert paired.index.equals(
        pd.date_range(paired.index[0], paired.index[-1], freq="min")
    )
    assert feat.interval_start.is_unique and feat.interval_start.is_monotonic_increasing
    return paired, feat


def build():
    """Construct the executable OOS minute clock and verify its overlap with the 2025 tape."""
    paired, feat = source_inputs()
    anchor = fc.anchor(feat, "OHL", 1)
    # The signal uses an additively adjusted contract. Convert its fitted
    # log-price elasticity back to the unadjusted contract used for execution.
    elasticity = (
        anchor.beta_coefficient * np.exp(feat.future_log) / np.exp(feat.log_futures)
    )
    feat["beta_prior"] = elasticity
    feat["roll_ols_innovation"] = fc.anchor(feat, "Roll_original", 1).innovation
    feat["available_at"] = feat.interval_start + pd.Timedelta(minutes=1)
    feat[
        ["available_at", "date", "contract", "roll_ols_innovation", "joint_observed"]
    ].to_parquet(HERE / "roll_ols.parquet", index=False, compression="zstd")
    previous = pd.read_parquet(
        ROT.parent / "estimator/anchor/signals.parquet",
        columns=[
            "interval_start",
            "available_at",
            "date",
            "beta_prior",
            "signal_segment_id",
            "contract",
        ],
    )
    first, old_end = previous.interval_start.iloc[0], previous.available_at.iloc[-1]
    g = paired.loc[first : STOP - pd.Timedelta(minutes=1)].copy()
    g.index.name = "interval_start"
    g = g.reset_index()
    g["available_at"] = g.interval_start + pd.Timedelta(minutes=1)
    g["decision_open"] = g.available_at.isin(paired.index[paired.trade_session])
    g["date"] = pd.to_datetime(g.session_end_date).ffill().bfill()
    # The published execution hedge is defined only at fresh price observations.
    g["beta_prior"] = g.interval_start.map(feat.set_index("interval_start").beta_prior)
    for src, dest in [("spot", "etf"), ("future", "futures")]:
        for fld in ["open", "close"]:
            g[dest + "_" + fld] = g[src + "_" + fld].where(g[src + "_volume"].gt(0))
        g[src] = g[dest + "_close"]
    for fld in ["open", "close"]:
        g[fld + "_observed"] = (
            g.trade_session & g["etf_" + fld].gt(0) & g["futures_" + fld].gt(0)
        )
    contracts = pd.DataFrame(
        json.loads((BTC / "combined/contracts.json").read_text(encoding="utf-8-sig"))[
            "contracts"
        ]
    ).set_index("contract")
    cut = pd.to_datetime(
        contracts.last_trade_date.astype(str) + " 16:00"
    ).dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(
        None
    ) - pd.Timedelta(minutes=10)
    # A fresh closing print can update history at the closing bell. An entry
    # also needs an open decision minute and time remaining before expiry.
    g["can_enter"] = (
        g.close_observed & g.decision_open & g.available_at.lt(g.contract.map(cut))
    )
    trade = g.loc[g.trade_session].copy()
    valid = trade.open_observed & trade.close_observed
    same = (
        valid
        & valid.shift(fill_value=False)
        & trade.date.dt.to_period("M").eq(trade.date.dt.to_period("M").shift())
    )
    for col in ("contract", "signal_segment_id"):
        same &= trade[col].eq(trade[col].shift())
    block = (~same).cumsum().where(valid)
    counts = block.value_counts()
    g["block"] = (
        block.where(block.isin(counts[counts > 32].index))
        .reindex(g.index)
        .fillna(-1)
        .astype(int)
    )
    archived = pd.read_parquet(
        ROT / "old_center.parquet",
        columns=[
            "block",
            "available_at",
            "trade_session",
            "close_observed",
            "etf_close",
            "futures_close",
        ],
    )
    old = g[g.available_at <= old_end].reset_index(drop=True)
    assert old.available_at.equals(archived.available_at)
    for k in ["block", "trade_session", "close_observed", "etf_close", "futures_close"]:
        np.testing.assert_array_equal(old[k], archived[k], err_msg=k)
    real = old.block.ge(0) & old.close_observed
    np.testing.assert_allclose(
        old.loc[real, "beta_prior"],
        previous.loc[real, "beta_prior"],
        atol=1.0e-10,
        rtol=0,
        equal_nan=True,
    )
    dst = HERE / "physical.parquet"
    g.to_parquet(dst.with_suffix(".pending"), index=False, compression="zstd")
    dst.with_suffix(".pending").replace(dst)
    oos = g[g.date.dt.year.eq(2026) & g.trade_session].copy()
    oos["month"] = oos.date.dt.to_period("M").astype(str)
    summary = (
        oos.groupby("month")
        .agg(
            first_cme_date=("date", "min"),
            last_cme_date=("date", "max"),
            cme_sessions=("date", "nunique"),
            scheduled_minutes=("date", "size"),
            observed_joint_closes=("close_observed", "sum"),
            observed_open_close=("open_observed", "sum"),
            executable_signal_minutes=("can_enter", "sum"),
        )
        .reset_index()
    )
    out = HERE.parents[1] / "outputs/btc_forward_2026"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "coverage.csv", index=False)
    print(
        "2025 exact blocks/price observations/beta reference pass",
        len(old),
        int(real.sum()),
        flush=True,
    )
    print(summary.to_string(index=False), flush=True)
    print(
        "sample",
        oos.available_at.iloc[0],
        oos.available_at.iloc[-1],
        len(oos),
        int(oos.can_enter.sum()),
        flush=True,
    )


if __name__ == "__main__":
    build()
