"""Show the fee gate and a funded BTC/MBT round trip on synthetic prices."""

import math

from btc_mbt.accounting.fees import CalendarFees
from btc_mbt.accounting.ledger import CAPITAL, FundedLedger
from btc_mbt.execution.pricing import MULT, coverage


def _fixed_order_only(*_args):
    """This worked example supplies exact quantities; it has no fitted sizing policy."""
    raise RuntimeError("Unexpected sizing request in the fixed-lot example")


def cost_gate_demo() -> dict:
    """Screen two quotes, then book the qualifying one-contract hedge through the real ledger."""
    fees = CalendarFees("primary")
    account = FundedLedger(
        fees, "pure", target_planner=_fixed_order_only, entry_planner=_fixed_order_only
    )
    opened, closed = "2025-06-16 15:01", "2025-06-16 15:02"
    spot, exit_price = 100_000.0, 100_600.0
    checks = []
    # Fix the hypothetical log-spread centre and hedge ratio at zero and one.
    # The production screen scales prospective convergence and cost per $10,000 gross.
    for future in (100_800.0, 102_000.0):
        room, cost = coverage(
            spot, future, 1.0, math.log(future / spot), fees.spot_rate(opened), fees.mbt_fee(opened)
        )
        clears = bool(room >= cost + 1.0)
        checks.append(
            {
                "spot": spot,
                "future": future,
                "room_bp": round(float(room), 4),
                "cost_bp": round(float(cost), 4),
                "clears_cost_plus_1bp": clears,
            }
        )
        if clears:
            # A close-price fill books slippage in cash once; the futures leg uses whole lots.
            account.fill(opened, 0, "BTC-USD", MULT, spot, "entry", True)
            account.fill(opened, 0, "MBTM25", -1, future, "entry", True)

    if not account.q:
        raise ValueError("The demo fixture did not admit the expected contract")
    account.fill(closed, 1, "BTC-USD", -account.spot, exit_price, "exit", True)
    account.fill(closed, 1, "MBTM25", -account.q, exit_price, "exit", True)
    net = account.nav(exit_price, exit_price) - CAPITAL
    return {
        "prices": "synthetic",
        "checks": checks,
        "leg_fills": len(account.fills),
        "gross_usd": round(net + account.fees_paid + account.slip_paid, 2),
        "fees_usd": round(account.fees_paid, 2),
        "slippage_usd": round(account.slip_paid, 2),
        "net_usd": round(net, 2),
        "end_btc": account.spot,
        "end_mbt_contracts": account.q,
    }
