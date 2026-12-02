"""Check development, policy provenance, receipt and frozen deployment before trading."""
from btc_mbt.signals.fixed_spot_panels import read_frozen_alarm
from btc_mbt.utils.artifacts import read_json, sha256_file


def verify_frozen_policy(ctx):
    """Reject mutable scores, unknown account rules and alarms produced from a different study."""
    frozen = read_json(ctx.selection_path)
    scores = ctx.selection_path.parent/"additive_development_candidates.csv"
    if frozen["candidates_sha256"] != sha256_file(scores):
        raise ValueError("Frozen development score file has changed")
    selected = frozen["decisions"]
    if [d["stage"] for d in selected] != ["liquidity with OLS","estimator","entry","wavelet","scale","hmm"]:
        raise ValueError("Frozen policy lacks the six registered development decisions")
    if frozen["initial_btc"]!=2 or frozen["unlimited_funding"] is not True:
        raise ValueError("Unexpected frozen funding profile")
    if frozen["deployment"]!=("active" if selected[-1]["incremental_usd"]>0 else "passive"):
        raise ValueError("Deployment differs from the registered positive-net rule")
    ctx.alarm = read_frozen_alarm(frozen,ctx.alarm_path,ctx.receipt_path,ctx.producing_policy)
    ctx.config = frozen
    return []
