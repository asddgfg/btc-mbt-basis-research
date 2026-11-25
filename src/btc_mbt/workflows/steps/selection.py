"""Run both development-only candidate accounts on the regenerated innovations."""


def select_candidates(ctx):
    """Evaluate lower arbitrage and upper replacement before either can read 2026 decisions."""
    # A shared economic first-order bound makes ties meaningful even with zero fills.
    ctx.worker("long/rerun.py", "execution")
    for month in range(3, 13):
        vintage = f"2025-{month:02d}"
        ctx.worker("arb/study.py", "cuts", vintage)
        # The production core command also evaluates its three downstream families
        # on this same clock, reusing the month's common 27-model matrix.
        ctx.worker("long/rerun.py", "month", "--stage", "core", "--month", vintage)
    ctx.worker("arb/study.py", "select", "--development-only")
    ctx.worker("long/rerun.py", "select")
    return [
        "arb/frozen_2025.json",
        "arb/legacy_selection_summary.json",
        "long/outputs/btc_reselect_2025/selection.json",
        "long/outputs/btc_reselect_2025/candidate_results.csv",
        "long/work/btc_reselect_2025/core_upper.parquet",
        "long/work/btc_reselect_2025/core_upper_thresholds.csv",
        "long/outputs/btc_reselect_2025/account/summary.json",
        "long/outputs/btc_reselect_2025/monthly.csv",
        "arb/monthly_2025_primary.csv",
        "arb/legacy_monthly_normalized.csv",
        "arb/primary_candidates.csv",
        "arb/primary_selection_by_stage.csv",
        "arb/tie_break_2025.json",
    ]
