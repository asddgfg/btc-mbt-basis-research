"""Apply the sealed arbitrage policy and verify its own OOS account provenance."""

from btc_mbt.workflows.strategies.policy_freeze.seals import verify_frozen


def replay_arbitrage(ctx):
    """Apply the sealed arbitrage policy and verify its own OOS account provenance."""
    seal = verify_frozen(ctx)
    ctx.worker("arb/study.py", "oos")
    verify_frozen(ctx)
    if ctx.read("arb/oos_completed.json")["freeze_sha256"] != seal["arbitrage"]:
        raise ValueError("The forward ledger used a different arbitrage policy")
    return [
        "arb/oos_completed.json",
        "arb/monthly_normalized.csv",
        "arb/oos_signal_gate.csv",
        *(
            f"arb/ledgers/2026/primary/{name}"
            for name in ("daily.csv", "fills.csv", "monthly.csv", "trades.csv", "summary.json")
        ),
    ]
