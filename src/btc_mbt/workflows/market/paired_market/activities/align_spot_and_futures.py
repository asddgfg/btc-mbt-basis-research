"""Align real trade prices and signal-only carried marks in monthly intermediate files."""

from ...utils import native_io
from ...utils.native_io import _books, _parquet


def align_spot_and_futures(ctx):
    """Align real trade prices and signal-only carried marks in monthly intermediate files."""
    native_io.run_market_activity(ctx, "pair")
    return [
        "market/paired_build/chain.csv",
        "market/paired_build/bridges.csv",
        *ctx.files("market/paired_build/paired/*.parquet"),
    ]


def pair(study, bitcoin):
    """Apply the same mark carry, segment and joint-fill rules used by the original market CLI."""
    import pandas as pd
    from btc_mbt.market.tape import write_paired_tape

    market = study / "market"
    write_paired_tape(
        market / "clean/spot",
        market / "paired_build",
        _books(study),
        pd.read_parquet(market / "calendar/clock.parquet"),
        pd.read_parquet(market / "roll_chain/chain.parquet"),
        pd.read_parquet(market / "roll_chain/bridges.parquet"),
    )
