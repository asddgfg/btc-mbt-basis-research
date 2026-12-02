"""Build contiguous minute grids and retain distinguishable signal and trade prices."""

import os
import numpy as np
import pandas as pd

from btc_mbt.utils.artifacts import read_json
from .bars import PRICE, check_bars, load_sources
from .calendar import ONE, calendar_minutes
from .contracts import contract_chain


def signal_marks(data, leg):
    """Add signal-only marks in place, carrying one immediately preceding trade.

    The raw execution column stays missing. A change of contract, session or
    timestamp continuity invalidates the carried price.
    """
    p = data[leg + "_close"]
    same = data.contract.eq(data.contract.shift()) & data.session_end_date.eq(
        data.session_end_date.shift()
    )
    adjacent = data.index.to_series().diff().eq(ONE)
    carried = (
        adjacent
        & data.trade_session
        & data.trade_session.shift(fill_value=False)
        & same
        & p.isna()
        & p.shift().notna()
    )
    data[leg + "_carried"] = carried
    data[leg + "_signal_close"] = p.mask(carried, p.shift()).where(data.trade_session)


def make_market(base, coinbase, dest, stop=None, preview=False, *, coverage_audit):
    """Write monthly paired tapes, the named-contract chain and roll bridges from
    Coinbase and CME inputs.
    """
    if preview and (not stop or "preview" not in dest.name.lower()):
        raise ValueError("Use a separate preview destination and explicit cutoff")
    meta, contracts = load_sources(base, pd.Timestamp(stop, tz="UTC") if preview else None)
    if not preview:
        coverage = coverage_audit(base, dest / "coverage")
        if coverage.missing_all_eligible_minutes.gt(0).any():
            missing = int(coverage.missing_all_eligible_minutes.sum())
            raise ValueError(
                f"{missing} verified active 2025 near-month sessions have no Massive trade bars. "
                "Cannot construct the requested in-sample fit and independent deployment."
            )
    events = (
        read_json(base / "schedules.json")["results"] if (base / "schedules.json").exists() else []
    )
    clock, ends = calendar_minutes(contracts, events)
    if stop:
        clock = clock.loc[clock.index < pd.Timestamp(stop, tz="UTC")]
    mapping, bridges = contract_chain(meta, contracts, clock, ends)
    write_paired_tape(coinbase, dest, contracts, clock, mapping, bridges)
    return mapping, bridges


def write_paired_tape(coinbase, dest, contracts, clock, mapping, bridges):
    """Align the selected outright and spot trades on the previously certified market clock."""
    out = clock.join(mapping, on="session_end_date")
    for field in ("contract", "signal_offset", "signal_segment_id", "expiry"):
        out[field] = out[field].ffill().fillna(mapping.iloc[0][field])
    for field in PRICE + ["volume", "transactions"]:
        out["future_" + field] = np.nan
    for contract, positions in out.groupby("contract", sort=False).indices.items():
        raw = contracts.get(contract)
        if raw is None:
            continue
        idx = out.index[positions].intersection(raw.index)
        out.loc[idx, ["future_" + k for k in PRICE + ["volume", "transactions"]]] = raw.loc[
            idx, PRICE + ["volume", "transactions"]
        ].to_numpy()
    dest.mkdir(exist_ok=True, parents=True)
    mapping.to_csv(dest / "chain.csv")
    bridges.to_csv(dest / "bridges.csv", index=False)
    folder = dest / "paired"
    folder.mkdir(exist_ok=True)
    for month in pd.period_range(out.index.min().date(), out.index.max().date(), freq="M"):
        source = coinbase / f"BTC-USD_{month}.parquet"
        spot = pd.read_parquet(source)
        if "time" in spot:
            spot = spot.set_index("time")
        spot.index = pd.to_datetime(spot.index, utc=True)
        spot = check_bars(spot, "BTC-USD")
        idx = out.loc[str(month)].index
        out.loc[idx, ["spot_" + k for k in PRICE + ["volume"]]] = spot.reindex(idx)[
            PRICE + ["volume"]
        ].to_numpy()
    for leg in ["spot", "future"]:
        signal_marks(out, leg)
    out["joint_tradable"] = out.trade_session & out.spot_open.notna() & out.future_open.notna()
    out.index.name = "time"
    for month, frame in out.groupby(out.index.strftime("%Y-%m")):
        path = folder / (month + ".parquet")
        tmp = path.with_suffix(".part")
        frame.to_parquet(tmp, index=True, compression="zstd")
        os.replace(tmp, path)
