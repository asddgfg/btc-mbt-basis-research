"""Execute the selected 2025 candidate once over the blind calendar and publish both policies."""
from btc_mbt.reporting.fixed_spot_ledgers import save_account


def replay_frozen_policy(ctx):
    """Apply the frozen hurdle and sizing to the named CME outrights with all costs included."""
    result = ctx.replay(ctx.market,ctx.alarm,cash_usd=0.,hurdle_bp=ctx.config["extra_bp"],
                        sizing=ctx.config["sizing"],detailed=True,lot_cap=20,unlimited_funding=True)
    save_account(ctx.output,2026,result,ctx.config["deployment"])
    return ["additive_2026_deployed_monthly.csv"]
