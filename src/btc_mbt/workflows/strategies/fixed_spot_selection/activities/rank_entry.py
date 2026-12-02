"""Evaluate three prospective cost hurdles and three native entry schedules."""
from btc_mbt.signals.fixed_spot_panels import HURDLES, METHODS


def rank_entry(ctx):
    """Lock the score-maximizing entry configuration before assessing optional transformations."""
    options = {f"{bp}bp_{method}": (bp,method) for bp in HURDLES for method in METHODS}
    scores = {k: ctx.score("entry",k,ctx.alarm,bp,method) for k,(bp,method) in options.items()}
    ctx.bp,ctx.method = options[ctx.choose("entry",scores,options)]
    return []
