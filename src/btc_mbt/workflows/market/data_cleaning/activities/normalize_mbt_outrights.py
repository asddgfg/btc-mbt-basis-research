"""Validate each named contract and apply the original historical date-label repair."""

from ...utils import native_io
from ...utils.native_io import _parquet


def normalize_mbt_outrights(ctx):
    """Validate each named contract and apply the original historical date-label repair."""
    native_io.run_market_activity(ctx, "clean-futures")
    return ctx.files("market/clean/futures/MBT*.parquet")


def clean_futures(study, bitcoin):
    """Normalize traded futures OHLCV, including historical session label corrections."""
    from btc_mbt.market.bars import load_sources

    _, books = load_sources(bitcoin / "combined")
    for symbol, frame in books.items():
        _parquet(frame, study / "market/clean/futures" / (symbol + ".parquet"))
