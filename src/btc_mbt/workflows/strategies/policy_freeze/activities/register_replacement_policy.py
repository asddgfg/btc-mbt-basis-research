"""Predeclare the passive tie-break and active comparison before any 2026 replay."""

from btc_mbt.workflows.strategies.policy_freeze.seals import POLICIES


def register_replacement_policy(ctx):
    """Predeclare the passive tie-break and active comparison before any 2026 replay."""
    ctx.worker("long/rerun.py", "freeze-selected")
    return [POLICIES["replacement"], "long/freeze.sha256"]
