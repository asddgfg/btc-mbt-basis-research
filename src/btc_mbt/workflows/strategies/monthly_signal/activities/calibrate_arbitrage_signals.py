"""Materialize the lower-tail candidates and calibration thresholds for a single month."""


def arbitrage_signals(ctx, month):
    """Materialize the lower-tail candidates and calibration thresholds for a single month."""
    base = f"arb/is_alarms/{month}"
    script = ctx.workflow_worker("strategies/monthly_signal/workers/ordered_arbitrage_worker.py")
    ctx.native(script, ctx.study / "arb", month)
    return [f"{base}.parquet", f"{base}.csv"]
