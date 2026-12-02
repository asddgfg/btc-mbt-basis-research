"""Select lower-tail components and produce funded ledgers under both fee schedules."""


def rank_arbitrage(ctx):
    """Select lower-tail components and produce funded ledgers under both fee schedules."""
    ctx.worker("arb/study.py", "select", "--development-only")
    return [
        "arb/frozen_2025.json",
        "arb/legacy_selection_summary.json",
        "arb/monthly_2025_primary.csv",
        "arb/legacy_monthly_normalized.csv",
        "arb/primary_candidates.csv",
        "arb/primary_selection_by_stage.csv",
        "arb/tie_break_2025.json",
        "arb/archived_scorecard_differences.csv",
        "arb/selection.csv",
        "arb/selection_by_stage.csv",
        *(
            f"arb/ledgers/2025/{scenario}/{file}"
            for scenario in ("primary", "legacy")
            for file in ("daily.csv", "fills.csv", "monthly.csv", "trades.csv", "summary.json")
        ),
    ]
