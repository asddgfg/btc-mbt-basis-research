"""Prepare a CME-session event clock and executable named MBT quotes for the fixed-BTC study."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from btc_mbt.accounting.fees import CalendarFees
from btc_mbt.execution.pricing import MULT


MBT_TICK_USD = 5.0  # One tick per BTC, or USD 0.50 per micro contract.


@dataclass(frozen=True)
class Market:
    """CME clearing-day clock and per-contract quotes. Only open/close arrays permit fills."""

    tape: pd.DataFrame
    dates: pd.DatetimeIndex
    month_ends: np.ndarray
    day_ends: np.ndarray
    decision: np.ndarray
    spot: np.ndarray
    spot_open: np.ndarray
    spot_mark: np.ndarray
    symbols: list[str]
    active: np.ndarray
    opens: list[np.ndarray]
    closes: list[np.ndarray]
    marks: list[np.ndarray]
    cut: np.ndarray
    expiry: np.ndarray
    minutes: np.ndarray
    fee: np.ndarray
    room: np.ndarray
    cost: np.ndarray
    eligible: np.ndarray


def _clock(table_path, columns):
    """Decode timestamps as UTC and reject duplicate or reversed availability times."""
    table = pd.read_parquet(table_path, columns=["available_at", *columns])
    table["available_at"] = pd.to_datetime(table["available_at"], utc=True).dt.tz_localize(None)
    table = table.set_index("available_at", verify_integrity=True)
    if table.index.hasnans or not table.index.is_monotonic_increasing:
        raise ValueError(f"Invalid timestamp order in {Path(table_path).name}")
    return table


def _contract_expirations(path):
    """Read delivery dates at the registered 16:00 London cutoff, respecting UK daylight time."""
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))["contracts"]
    expirations = {}
    for record in records:
        symbol = record["contract"]
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", symbol):
            raise ValueError(f"Invalid named MBT contract {symbol!r}")
        if symbol in expirations:
            raise ValueError(f"Duplicate contract in calendar: {symbol}")
        deadline = pd.Timestamp(f"{record['last_trade_date']} 16:00", tz="Europe/London")
        expirations[symbol] = deadline.tz_convert("UTC").tz_localize(None)
    return expirations


def _contract_quotes(bars_dir, symbol, clock):
    """Align positive-volume trade bars to their availability one minute after the bar starts."""
    path = Path(bars_dir) / f"{symbol}.csv.gz"
    raw = pd.read_csv(path, usecols=["time", "open", "close", "volume"])
    raw = raw.loc[raw["volume"].gt(0)].copy()
    if not (
        np.isfinite(raw[["open", "close"]]).all().all() and raw[["open", "close"]].gt(0).all().all()
    ):
        raise ValueError(f"Invalid positive-volume trade in {symbol}")
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw["time"], utc=True)).tz_localize(None)
    raw.index = raw.index + pd.Timedelta(minutes=1)
    if raw.index.hasnans or not raw.index.is_unique:
        raise ValueError(f"Invalid or duplicate trade timestamp in {symbol}")
    aligned = raw[["open", "close"]].reindex(clock)
    # A carried mark can value inventory. A roll, entry or exit needs a fresh trade.
    return (
        aligned["open"].to_numpy(),
        aligned["close"].to_numpy(),
        aligned["close"].ffill().to_numpy(),
    )


def load_market(*, year, execution_tape, physical_minutes, contracts_file, bars_dir):
    """Load one registered 2025/2026 slice from four explicit inputs.

    Both parquet tables use right-end UTC timestamps named `available_at`. The
    execution tape supplies clearing dates, the causal active contract, prices,
    event IDs, hedge ratios and centers. The physical-minute table supplies the
    CME session and decision flags and Coinbase prices. Named contract trade
    bars use UTC **start** minutes. The calendar uses CME last-trade dates.
    """
    if year not in (2025, 2026):
        raise ValueError("The registered tariff and experiment cover 2025 and 2026")
    tape = _clock(
        execution_tape,
        [
            "date",
            "contract",
            "can_enter",
            "spot",
            "future",
            "upper_event",
            "upper_beta",
            "upper_center",
            "upper_room_bp",
        ],
    )
    tape["date"] = pd.to_datetime(tape["date"])
    tape = tape.loc[tape["date"].dt.year.eq(year)]
    if tape.empty:
        raise ValueError(f"No CME clearing dates for {year} in the execution tape")
    clock = tape.index
    physical = _clock(physical_minutes, ["decision_open", "trade_session", "etf_open", "etf_close"])
    physical = physical.loc[clock]
    for flags in (physical["trade_session"], physical["decision_open"], tape["can_enter"]):
        if flags.isna().any() or not pd.api.types.is_bool_dtype(flags):
            raise ValueError(f"Invalid boolean market flag {flags.name}")
    if not physical["trade_session"].all():
        raise ValueError("The overlay clock includes a non-trading CME minute")

    expirations = _contract_expirations(contracts_file)
    missing = set(tape["contract"].unique()) - expirations.keys()
    if missing:
        raise ValueError(f"Missing contract calendar entries: {missing}")
    symbols = sorted(tape["contract"].unique(), key=expirations.__getitem__)
    scheduled = sorted(expirations, key=expirations.__getitem__)
    following = scheduled.index(symbols[-1]) + 1
    if following < len(scheduled):
        symbols.append(scheduled[following])
    quotes = [_contract_quotes(bars_dir, symbol, clock) for symbol in symbols]
    opens, closes, marks = (list(group) for group in zip(*quotes))
    active = tape["contract"].map({s: i for i, s in enumerate(symbols)}).to_numpy(dtype=np.int16)
    spot = physical["etf_close"].to_numpy()
    eligible = tape["can_enter"].to_numpy() & tape["upper_event"].ge(0).to_numpy()
    if year == 2025:
        # The development folds use January and February for initial training/calibration.
        eligible &= tape["date"].ge("2025-03-01").to_numpy()
    rows = np.flatnonzero(eligible)
    futures = tape["future"].to_numpy()
    executable = np.array([closes[active[i]][i] for i in rows])
    if (
        not np.isfinite(executable).all()
        or not np.isfinite(spot[rows]).all()
        or not np.allclose(futures[rows], executable, rtol=0, atol=1e-7)
        or not np.allclose(tape["spot"].to_numpy()[rows], spot[rows], rtol=0, atol=1e-7)
    ):
        raise ValueError("Eligible execution prices disagree with actual spot or named MBT trades")

    # Commission is constant within a UTC month. Reuse the public, dated fee book.
    month_index = clock.to_period("M")
    tariff = CalendarFees("primary")
    rates = {month: tariff.mbt_fee(month.to_timestamp()) for month in month_index.unique()}
    fee = month_index.map(rates).to_numpy(dtype=float)
    beta = tape["upper_beta"].to_numpy()
    cost = 10_000 * beta / ((1 + beta) * futures * MULT) * (2 * fee + 2 * MULT * MBT_TICK_USD)
    if not np.isfinite(cost[rows]).all():
        raise ValueError("Incomplete futures costs on an eligible entry minute")
    dates = pd.DatetimeIndex(tape["date"])
    months = dates.to_period("M")
    days = dates.to_numpy(dtype="datetime64[D]")
    expiry = np.array([expirations[symbol].value for symbol in symbols], dtype=np.int64)
    return Market(
        tape,
        dates,
        np.r_[months[1:] != months[:-1], True],
        np.r_[days[1:] != days[:-1], True],
        physical["decision_open"].to_numpy(),
        spot,
        physical["etf_open"].to_numpy(),
        physical["etf_close"].ffill().to_numpy(),
        symbols,
        active,
        opens,
        closes,
        marks,
        expiry - pd.Timedelta(minutes=10).value,
        expiry,
        clock.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        fee,
        tape["upper_room_bp"].to_numpy(),
        cost,
        eligible,
    )
