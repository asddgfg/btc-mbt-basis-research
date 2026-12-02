"""Validate timestamps, traded prices and volume, preserving absent Coinbase minutes."""

from ...utils import native_io
from ...utils.native_io import _parquet


def normalize_coinbase_minutes(ctx):
    """Validate timestamps, traded prices and volume, preserving absent Coinbase minutes."""
    native_io.run_market_activity(ctx, "clean-spot")
    return ctx.files("market/clean/spot/BTC-USD_*.parquet")


def clean_spot(study, bitcoin):
    """Clean each raw spot month without creating trades in empty minutes."""
    import pandas as pd
    from btc_mbt.market.bars import check_bars

    for source in sorted((bitcoin / "coinbase").glob("BTC-USD_*.parquet")):
        data = pd.read_parquet(source)
        if "time" in data:
            data = data.set_index("time")
        data.index = pd.to_datetime(data.index, utc=True)
        clean = check_bars(data, source.stem)
        _parquet(clean, study / "market/clean/spot" / source.name)
