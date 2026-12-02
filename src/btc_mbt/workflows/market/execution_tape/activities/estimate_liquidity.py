"""Recompute the rolling liquidity estimates used by both accounts and the model fits."""


def estimate_liquidity(ctx):
    """Recompute the rolling liquidity estimates used by both accounts and the model fits."""
    ctx.worker("upstream/fresh.py", "liquidity")
    return [
        "upstream/liquidity_ready.json",
        *ctx.files("market/engine_r216/features/1m/BTC/*/liquidity.parquet"),
    ]
