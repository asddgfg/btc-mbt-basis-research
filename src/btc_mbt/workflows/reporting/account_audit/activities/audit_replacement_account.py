"""Run the audit replacement account activity."""


def audit_replacement_account(ctx):
    """Compare historical and rebuilt candidate scorecards, daily balances and clearing months."""
    ctx.worker("long/check_comparison.py")
    return [
        f"long/{name}"
        for name in (
            "completed.json",
            "candidate_differences.csv",
            "monthly_differences.csv",
            "forward_differences.csv",
        )
    ]
