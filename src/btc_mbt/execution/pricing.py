"""Executable round-trip pricing for Coinbase BTC and CME micro Bitcoin futures."""

import numpy as np

MULT = 0.1  # BTC per CME micro Bitcoin futures contract.


def adverse(ref, buy, spot):
    """Apply one basis point to spot or one tick to MBT, rounding adversely to the price grid."""
    if spot:
        v = ref * (1.0001 if buy else 0.9999) / 0.01
        return (np.ceil(v - 1e-8) if buy else np.floor(v + 1e-8)) * 0.01
    return (np.ceil(ref / 5 - 1e-8) + 1 if buy else np.floor(ref / 5 + 1e-8) - 1) * 5


def coverage(s, f, b, gap, rate, future_fee):
    """Price convergence and two executable round trips on $10,000 gross notional.

    Inputs accept scalar prices, arrays or index-aligned pandas Series. A hedge
    ratio of one gives each leg $5,000. Contract lots here can be fractional
    because this is the pre-order economic gate. The funded planner rounds
    each admitted order to the exchange's actual lot size.
    """
    units = 10_000 / ((1 + b) * s)
    lots = 10_000 * b / ((1 + b) * f * MULT)
    spot_buy, spot_sell = adverse(s, True, True), adverse(s, False, True)
    future_buy, future_sell = adverse(f, True, False), adverse(f, False, False)
    room = 10_000 * gap / (1 + b)
    cost = units * ((spot_buy + spot_sell) * rate + spot_buy - spot_sell) + lots * (
        2 * future_fee + MULT * (future_buy - future_sell)
    )
    return room, cost
