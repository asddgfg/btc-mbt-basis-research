"""Verify observed executable prices, clearing dates and clock against the release."""


def build_executable_market(ctx):
    """Verify observed executable prices, clearing dates and clock against the release."""
    ctx.worker("market_stages.py", "physical")
    if any(r["changed_cells_by_column"] for r in ctx.read("market/physical_ready.json").values()):
        raise ValueError("Reconstructed executable prices or timestamps differ")
    return ["market/physical_ready.json", "market/physical.parquet", "market/roll_ols.parquet"]
