"""Compare one child family with its surviving parent and the two clock diagnostics."""
from btc_mbt.signals.fixed_spot_panels import OPTIONAL


def rank_optional(ctx, *, stage, key):
    """Rank child candidates on the selected upstream recipe with the entry rules locked."""
    panel = ctx.panels.load(stage,ctx.config)
    if not panel.unrestricted.equals(ctx.alarm):
        raise ValueError(f"{stage} unrestricted parent does not reproduce its selected upstream alarm")
    scores = {}
    for name in panel:
        control = name in ("clock", "shared")
        result = ctx.score(stage,name,panel[name],ctx.bp,ctx.method,control=control)
        if not control:
            scores[name] = result
    winner = ctx.choose(stage,scores,("unrestricted", *OPTIONAL[stage]))
    ctx.config[key] = None if winner == "unrestricted" else winner
    ctx.alarm = panel[winner]
    return []
