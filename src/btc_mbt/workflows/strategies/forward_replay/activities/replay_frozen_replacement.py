"""Apply the predeclared passive and active replacement policies on the held-out clock."""

from btc_mbt.workflows.strategies.policy_freeze.seals import verify_frozen


def replay_replacement(ctx):
    """Apply the predeclared passive and active replacement policies on the held-out clock."""
    verify_frozen(ctx)
    ctx.worker("long/rerun.py", "forward")
    verify_frozen(ctx)
    return [
        "long/monthly_normalized.csv",
        "long/outputs/btc_forward_2026/upper/entry_checks_by_month.csv",
        "long/outputs/btc_forward_2026/upper/monthly_strategy_pnl.csv",
    ]
