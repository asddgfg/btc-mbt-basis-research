"""Score long replacement against the same BTC base and preserve all joined signals."""

from btc_mbt.workflows.strategies.candidates import UPPER_FAMILIES


def rank_replacement(ctx):
    """Score long replacement against the same BTC base and preserve all joined signals."""
    ctx.worker("long/rerun.py", "select")
    joined = [
        "core_upper",
        *(
            f"{family}_upper_Roll_original_ols_none_none"
            for family in UPPER_FAMILIES
            if family != "core"
        ),
    ]
    return [
        "long/outputs/btc_reselect_2025/selection.json",
        "long/outputs/btc_reselect_2025/candidate_results.csv",
        *(
            f"long/work/btc_reselect_2025/{family}{suffix}"
            for family in joined
            for suffix in (".parquet", "_thresholds.csv")
        ),
    ]
