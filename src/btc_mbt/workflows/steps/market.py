"""Rebuild the named-contract tape and its causal minute execution clock."""


def build_market(ctx):
    """Use raw spot/contract bars; fit liquidity only after applying the historical cutoff."""
    market = ctx.study / "market/engine_r216"
    ctx.native(
        ctx.bitcoin / "engine_market.py",
        "--massive",
        ctx.bitcoin / "combined",
        "--coinbase",
        ctx.bitcoin / "coinbase",
        "--out",
        market,
        "--stop",
        "2026-11-21",
    )
    ctx.worker("market_stages.py", "market")
    if not ctx.read("market/engine_r216/cutoff_ready.json")["matched_rows"]:
        raise ValueError("Reconstructed market minutes differ from the registered feed")
    ctx.worker("upstream/fresh.py", "liquidity")
    ctx.worker("market_stages.py", "physical")
    physical = ctx.read("market/physical_ready.json")
    if any(item["changed_cells_by_column"] for item in physical.values()):
        raise ValueError("Reconstructed executable prices or timestamps differ")
    return [
        "market/engine_r216/ready.json",
        "market/engine_r216/cutoff_ready.json",
        "market/physical_ready.json",
        "upstream/liquidity_ready.json",
        "market/input_files.json",
        "market/physical.parquet",
        "market/roll_ols.parquet",
        "market/engine_r216/chain.csv",
        "market/engine_r216/bridges.csv",
        *ctx.files("market/engine_r216/paired/*.parquet"),
        *ctx.files("market/engine_r216/features/1m/BTC/*/liquidity.parquet"),
    ]
