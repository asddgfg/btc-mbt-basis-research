"""Persist market-open minutes, session boundaries, and the per-trade clearing date."""

from ...utils import native_io
from ...utils.native_io import _books, _parquet


def build_clearing_calendar(ctx):
    """Persist market-open minutes, session boundaries, and the per-trade clearing date."""
    native_io.run_market_activity(ctx, "calendar")
    return [
        "market/calendar/clock.parquet",
        "market/calendar/ends.json",
        *ctx.files("market/calendar/sessions/*.parquet"),
    ]


def calendar(study, bitcoin):
    """Calculate open minutes and persist the derived clearing dates used by the roll chain."""
    import pandas as pd
    from btc_mbt.market.calendar import calendar_minutes
    from btc_mbt.utils.artifacts import read_json, write_json

    books = _books(study)
    events = read_json(bitcoin / "combined/schedules.json")["results"]
    clock, ends = calendar_minutes(books, events)
    base = study / "market/calendar"
    cutoff = pd.Timestamp("2026-11-21", tz="UTC")
    _parquet(clock.loc[clock.index < cutoff], base / "clock.parquet")
    # calendar_minutes infers clearing dates in each contract table. Persist them
    # so contract_chain sees precisely the same previous-session volume as the original.
    for symbol, frame in books.items():
        _parquet(frame[["session_end_date"]], base / "sessions" / (symbol + ".parquet"))
    write_json(base / "ends.json", {str(day): str(end) for day, end in ends.items()})
