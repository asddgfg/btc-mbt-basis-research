"""Read named contract records and validate traded OHLCV minutes."""

import numpy as np
import pandas as pd

from btc_mbt.utils.artifacts import read_json

PRICE = ["open", "high", "low", "close"]


def check_bars(rows, label):
    """Validate exchange trade bars and return them in minute order.

    A bar represents an actual trade, so all four prices and its volume must be
    finite and strictly positive. Missing minutes belong in the session grid.
    """
    idx = rows.index
    if not idx.is_unique or not (idx == idx.floor("min")).all():
        raise ValueError(f"Duplicate or misaligned {label} data")
    fields = rows[PRICE + ["volume"]]
    good = fields.gt(0).all(axis=1) & np.isfinite(fields).all(axis=1)
    good &= rows.high.ge(rows[["open", "close", "low"]].max(axis=1))
    good &= rows.low.le(rows[["open", "close", "high"]].min(axis=1))
    if not good.all():
        raise ValueError(f"Invalid OHLCV row in {label}")
    return rows.sort_index()


def load_sources(base, preview_stop=None):
    """Load individual-contract OHLCV and metadata, optionally truncating the preview
    at an exclusive UTC cutoff.
    """
    catalog = read_json(base / "contracts.json")["contracts"]
    coverage = read_json(base / "coverage.json")
    if (
        not (coverage.get("complete") or coverage.get("retrieval_complete"))
        and preview_stop is None
    ):
        raise ValueError("Need the full historical contract-list and completed market pull")
    meta = pd.DataFrame(catalog).set_index("contract", verify_integrity=True)
    order = meta.sort_values("last_trade_date").index
    bars = {}
    for symbol in order:
        file = base / "bars" / f"{symbol}.csv.gz"
        if preview_stop is not None and not file.exists():
            continue
        r = pd.read_csv(file)
        if r.empty:
            continue
        if not r.contract.eq(symbol).all():
            raise ValueError(f"Contract identities disagree in {symbol}")
        r.index = pd.to_datetime(r.time, utc=True)
        if preview_stop is not None:
            r = r.loc[r.index < preview_stop]
            if r.empty:
                continue
        session_file = base / "early_sessions" / (symbol + ".json")
        if session_file.is_file() and r.session_end_date.isna().any():
            records = read_json(session_file).get("results", [])
            dated = sorted(
                (
                    pd.Timestamp(x["window_start"], unit="ns", tz="UTC"),
                    x["session_end_date"],
                )
                for x in records
                if x.get("window_start") is not None and x.get("session_end_date")
            )
            for i, (stamp, value) in enumerate(dated):
                if pd.Timestamp(value) >= pd.Timestamp("2025-03-17"):
                    continue
                bound = pd.Timestamp(value + " 16:00", tz="America/Chicago").tz_convert("UTC")
                if i + 1 < len(dated):
                    bound = min(bound, dated[i + 1][0])
                missing = r.session_end_date.isna() & (r.index >= stamp) & (r.index < bound)
                r.loc[missing, "session_end_date"] = value
        bars[symbol] = check_bars(r.drop(columns=["time", "ticker", "contract"]), symbol)
    return meta, bars
