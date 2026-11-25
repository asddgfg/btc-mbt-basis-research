"""2025 Coinbase Exchange spot and CME Globex MBT fees for a single simulated account."""

from bisect import bisect_left, bisect_right
from math import isfinite

import pandas as pd


DAY_NS = 86_400_000_000_000
FEB_2025 = pd.Timestamp("2025-02-01").value
START = pd.Timestamp("2025-01-01").value
END = pd.Timestamp("2026-01-01").value
# Coinbase Exchange taker table: March, June and December 2025 archives agree.
SPOT_THRESHOLDS = (
    10_000.0,
    50_000.0,
    100_000.0,
    1_000_000.0,
    15_000_000.0,
    75_000_000.0,
    250_000_000.0,
    400_000_000.0,
)
SPOT_BPS = (60, 40, 25, 20, 18, 16, 12, 8, 5)
SOURCES = {
    "coinbase_march": "https://web.archive.org/web/20250322215457/https://help.coinbase.com/en/exchange/trading-and-funding/exchange-fees",
    "coinbase_december": "https://web.archive.org/web/20251231163729/https://help.coinbase.com/en/exchange/trading-and-funding/exchange-fees",
    "coinbase_tier_basis": "https://help.coinbase.com/en/exchange/trading-and-funding/exchange-fees",
    "cme_january": "https://www.cmegroup.com/newsletters/quarterly-cryptocurrencies-report/2024-q3-cryptocurrency-insights.html",
    "cme_february": "https://www.cmegroup.com/company/files/cme-fee-schedule-2025-02-01.pdf",
    "cme_december": "https://www.cmegroup.com/company/files/cme-fee-schedule-2025-12-08.pdf",
    "ibkr_us_fixed": "https://web.archive.org/web/20250528041603/https://www.interactivebrokers.com/en/pricing/commissions-futures.php",
    "ibkr_current": "https://www.interactivebrokers.com/en/pricing/commissions-futures.php",
    "nfa": "https://www.nfa.futures.org/news/PDF/CFTC/2020-2029/20260526-Amendments-SD-MSP-Member-Dues.pdf",
}


def _ns(t):
    """Normalize a valid timestamp to elapsed nanoseconds for fee-window searches."""
    stamp = pd.Timestamp(t)
    if pd.isna(stamp):
        raise ValueError("A BTC fee observation requires a valid UTC timestamp")
    # Naive inputs are UTC as in the existing CME replay.
    return stamp.value


class Fees:
    """Pre-trade 30-day unsigned filled spot turnover and per-side MBT rates.

    Timestamps may be naive UTC or timezone aware. Rates at t use [t-30d,t).
    Submit fills chronologically after their cashflow has been accepted.
    The year-specific broker example assumes a US nonmember, IBKR fixed pricing.
    """

    def __init__(self, scenario="primary"):
        """Start the selected schedule with zero prior Coinbase spot turnover."""
        if scenario not in ("primary", "legacy"):
            raise ValueError(f"Unknown fee scenario {scenario}")
        self.scenario = scenario
        self._spot_times = []
        self._cumulative = [0.0]

    def prior_spot_usd(self, t):
        """Sum filled spot notionals in the half-open window from t minus 30 days through t exclusive."""
        time = _ns(t)
        start = bisect_left(self._spot_times, time - 30 * DAY_NS)
        # Exclude all fills at t so simultaneous legs share the same pre-trade tier.
        end = bisect_left(self._spot_times, time)
        return self._cumulative[end] - self._cumulative[start]

    def spot_rate(self, t):
        """Return the per-side Coinbase fee fraction applicable immediately before execution."""
        if self.scenario == "legacy":
            return 0.001
        return SPOT_BPS[bisect_right(SPOT_THRESHOLDS, self.prior_spot_usd(t))] / 10_000.0

    def record_spot(self, t, notional_usd):
        """Append one nonnegative executed USD notional in chronological order."""
        amount = float(notional_usd)
        time = _ns(t)
        if not isfinite(amount) or amount < 0:
            raise ValueError("Supply the nonnegative filled spot USD notional")
        if self._spot_times and self._spot_times[-1] > time:
            raise ValueError("Spot fills must be committed in timestamp order")
        self._spot_times.append(time)
        self._cumulative.append(self._cumulative[-1] + amount)

    def spot_fee(self, t, notional_usd, record=False):
        """Quote the fee in dollars, optionally committing the fill to subsequent fee tiers."""
        amount = float(notional_usd)
        if not isfinite(amount) or amount < 0:
            raise ValueError("Supply the nonnegative filled spot USD notional")
        fee = self.spot_rate(t) * amount
        if record:
            self.record_spot(t, amount)
        return fee

    def mbt_fee(self, t):
        """USD per contract-side; MBT and MET have different exchange and IBKR fees."""
        if self.scenario == "legacy":
            return 0.50
        time = _ns(t)
        if time < START or time >= END:
            raise ValueError("The MBT tariff was validated only for calendar year 2025")
        # IBKR fixed $0.85 + NFA $0.02 + CME $1.00 January/$1.15 afterwards.
        return 1.87 if time < FEB_2025 else 2.02


class CalendarFees(Fees):
    """Extend the registered per-contract broker schedule through December 2026."""

    def mbt_fee(self, t):
        """Charge the active USD-per-side rate on either side of the July 2026 boundary."""
        if self.scenario == "legacy":
            return super().mbt_fee(t)
        time = _ns(t)
        if time < END:
            return super().mbt_fee(t)
        if time >= pd.Timestamp("2027-01-01").value:
            raise ValueError("Outside the audited MBT tariff interval")
        return 2.02 if time < pd.Timestamp("2026-07-01").value else 2.01
