"""Rank the complete liquidity/estimator grid and lock the two upstream decisions."""
from btc_mbt.signals.fixed_spot_panels import FACTORS, MODELS


def rank_core(ctx):
    """Select the liquidity estimator on OLS first, then the forecast method for that factor."""
    panel = ctx.panels.load("core", ctx.config)
    net = {k: ctx.score("liquidity_estimator", k, panel[k], 0, "full") for k in panel}
    factor = ctx.choose("liquidity with OLS", {f: net[f + "_ols"] for f in FACTORS}, FACTORS)
    model = ctx.choose("estimator", {m: net[factor + "_" + m] for m in MODELS}, MODELS)
    ctx.config.update(factor=factor, model=model)
    ctx.alarm = panel[factor + "_" + model]
    return []
