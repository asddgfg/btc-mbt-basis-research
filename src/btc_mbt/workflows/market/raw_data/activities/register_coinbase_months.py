"""Register the complete BTC/USD monthly minute archive without contacting an exchange."""

from .._registration import register_partitions


def register_coinbase_months(ctx):
    """Register the complete BTC/USD monthly minute archive without contacting an exchange."""
    return register_partitions(ctx, "coinbase")
