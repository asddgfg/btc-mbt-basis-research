"""Apply both frozen rules to the 2026 held-out minutes."""

from .freeze import verify_frozen


def replay_frozen(ctx):
    """Bind the 2026 arbitrage ledger to its policy and retain incremental replacement P&L."""
    seal = verify_frozen(ctx)
    ctx.worker("arb/study.py", "oos")
    ctx.worker("long/rerun.py", "forward")
    verify_frozen(ctx)
    receipt = ctx.read("arb/oos_completed.json")
    if receipt["freeze_sha256"] != seal["arbitrage"]:
        raise ValueError("The forward ledger used a different arbitrage policy")
    return [
        "arb/oos_completed.json",
        "arb/monthly_normalized.csv",
        "long/monthly_normalized.csv",
        "arb/legacy_monthly_normalized.csv",
    ]
