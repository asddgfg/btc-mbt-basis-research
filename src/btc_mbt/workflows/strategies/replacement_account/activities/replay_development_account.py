"""Measure the broadest 2025 entry bound, base holdings and incremental monthly P&L."""


def replay_development_account(ctx):
    """Measure the broadest 2025 entry bound, base holdings and incremental monthly P&L."""
    ctx.worker("long/rerun.py", "execution")
    base = "long/outputs/btc_reselect_2025"
    return [
        "long/is_execution_done.json",
        "long/work/btc_extension_2025/signals.parquet",
        f"{base}/best_possible_entry_by_month.csv",
        f"{base}/monthly.csv",
        *(
            f"{base}/{account}/{report}"
            for account in ("account", "passive")
            for report in ("summary.json", "daily.csv", "fills.csv", "monthly.csv")
        ),
    ]
