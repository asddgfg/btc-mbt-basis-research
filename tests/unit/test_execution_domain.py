"""Verify the independently importable pricing, fee calendar, and funded account engine."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from btc_mbt.accounting.fees import CalendarFees, Fees
from btc_mbt.accounting.ledger import CAPITAL, FundedLedger
from btc_mbt.accounting.reports import monthly_results
from btc_mbt.execution.pricing import adverse, coverage
from btc_mbt.execution.replay import replay_account


def reject_planning(*args):
    """Fail if a flat pure-arbitrage replay sends an unexpectedly fundable order."""
    raise AssertionError("A disabled entry reached the position planner")


def empty_account(fees):
    """Construct the cash-only control with planning explicitly disabled."""
    return FundedLedger(fees, "pure", target_planner=reject_planning, entry_planner=reject_planning)


class ExecutionDomainTests(unittest.TestCase):
    """Cover behavior at the accounting and execution module boundaries."""

    def test_dated_contract_commission_uses_utc_and_preserves_legacy_tariff(self):
        """One instant, regardless of timezone notation, belongs to exactly one schedule."""
        primary = CalendarFees()
        self.assertEqual(primary.mbt_fee("2026-06-30 19:59:59-04:00"), 2.02)
        self.assertEqual(primary.mbt_fee("2026-06-30 20:00:00-04:00"), 2.01)
        self.assertEqual(CalendarFees("legacy").mbt_fee("2026-07-01"), 0.50)
        with self.assertRaises(ValueError):
            primary.mbt_fee("2027-01-01")
        with self.assertRaises(ValueError):
            Fees().mbt_fee("2026-07-01")

    def test_signed_cost_screen_broadcasts_without_losing_the_quote_index(self):
        """Check round-trip fees and adverse rounding for vector and scalar callers."""
        quotes = pd.Series([100_000.00, 100_001.00], index=[20, 13])
        np.testing.assert_array_equal(adverse(quotes, False, False), [99_995, 99_995])
        room, cost = coverage(
            quotes,
            quotes,
            1,
            pd.Series([0.01, -0.02], index=quotes.index),
            0.006,
            np.array([2.02, 2.01]),
        )
        self.assertEqual(list(room.index), [20, 13])
        self.assertEqual(list(cost.index), [20, 13])
        np.testing.assert_array_equal(room, [50, -100])
        self.assertAlmostEqual(cost.iloc[0], 0.05 * (200_000 * 0.006 + 20) + 0.5 * (4.04 + 1.0))

    def test_invalid_order_is_atomic_and_a_close_cannot_double_charge_slippage(self):
        """A rejected futures reversal leaves the book unchanged; the accepted exit pays once."""
        account = empty_account(Fees("legacy"))
        account.fill("2025-03-03", 0, "MBTH25", -2, 100_000, "entry", True)
        before = (account.cash, account.q, account.fees_paid, len(account.fills))
        with self.assertRaises(ValueError):
            account.fill("2025-03-04", 1, "MBTH25", 3, 99_000, "exit", True)
        self.assertEqual(before, (account.cash, account.q, account.fees_paid, len(account.fills)))
        account.fill("2025-03-04", 1, "MBTH25", 2, 99_000, "exit", True)
        self.assertEqual((account.fees_paid, account.slip_paid), (2.0, 2.0))
        self.assertEqual(account.cash, CAPITAL + 196)
        self.assertEqual(account.q, 0)

    def test_month_boundary_separates_marked_nav_from_closed_cycle_profit(self):
        """An outstanding November position is marked before realizing its cycle in December."""
        daily = pd.DataFrame(
            {
                "date": ["2025-11-28", "2025-12-01"],
                "nav": [CAPITAL + 275.72, CAPITAL + 269.73],
                "spot_qty": [2.0, 0.0],
                "mbt_lots": [-20, 0],
            }
        )
        cycles = pd.DataFrame({"exit_at": ["2025-12-01"], "active_net_usd": [269.73]})
        months = monthly_results(daily, cycles)
        np.testing.assert_allclose(months.mtm_net_usd, [275.72, -5.99], atol=1e-7)
        np.testing.assert_array_equal(months.closed_active_usd, [0, 269.73])

    def test_short_replay_uses_observed_sessions_without_2025_source_rewriting(self):
        """Two 2026 sessions with valid quotes but no alarms produce two flat daily marks."""
        clock = pd.to_datetime(["2026-01-30 21:00", "2026-02-02 21:00"])
        tape = pd.DataFrame(
            {
                "interval_start": clock - pd.Timedelta(minutes=1),
                "available_at": clock,
                "date": clock.normalize(),
                "contract": ["MBTG26"] * 2,
                "market_open": [True] * 2,
                "decision_open": [True] * 2,
                "settle": [False] * 2,
            }
        )
        signals = pd.DataFrame({"available_at": clock})
        for side in ("lower", "upper"):
            for col, value in (
                ("signal", False),
                ("event", -1),
                ("beta", 1),
                ("center", 0),
                ("room_bp", 0),
            ):
                signals[side + "_" + col] = value
        quote = {
            "open": np.array([100_000.0, 100_010.0]),
            "open_eligible": np.array([True, True]),
            "mark": np.array([100_000.0, 100_010.0]),
            "mark_asof": clock.to_numpy("datetime64[ns]"),
        }
        expiry = pd.to_datetime(["2026-02-27 16:00"])
        deadlines = pd.DataFrame(
            {"stop_entry_at": expiry, "start_exit_at": expiry, "expiry": expiry}, index=["MBTG26"]
        )
        book = ({"BTC-USD": quote, "MBTG26": quote}, None, deadlines)
        with tempfile.TemporaryDirectory() as dest:
            stats = replay_account(tape, book, signals, "pure", empty_account(CalendarFees()), dest)
            self.assertEqual(
                (stats["sessions"], stats["entries"], stats["end_nav"]), (2, 0, CAPITAL)
            )
            marks = pd.read_csv(Path(dest) / "monthly.csv")
            self.assertEqual(marks.month.tolist(), ["2026-01", "2026-02"])
            self.assertEqual(marks.mtm_net_usd.tolist(), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
