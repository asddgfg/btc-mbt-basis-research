"""Run the reconcile monthly returns activity."""

from .._artifacts import MONTHLY_CSV, atomic_copy


def reconcile_monthly_returns(ctx):
    """Compare both strategies' monthly net returns and counts, retaining the actual CSV."""
    ctx.worker("compare.py")
    # The native command historically writes the CSV in runtime/outputs, outside the
    # native study's receipt domain. Preserve its exact bytes beside comparison.json.
    src = ctx.runtime / "outputs/btc_mbt_full_rerun_20261125" / MONTHLY_CSV
    dst = ctx.artifact(MONTHLY_CSV)
    atomic_copy(src, dst)
    return [MONTHLY_CSV, "comparison.json"]
