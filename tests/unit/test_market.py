"""Exercise the market package on miniature CME sessions and named contracts."""

import unittest

import numpy as np
import pandas as pd

from btc_mbt.market.bars import check_bars
from btc_mbt.market.calendar import ONE, calendar_minutes
from btc_mbt.market.contracts import contract_chain
from btc_mbt.market.tape import signal_marks


class TradeBarsTests(unittest.TestCase):
    """Check the distinction between an observed trade and a signal-only price."""

    def test_one_minute_carry_never_fills_an_execution_price(self):
        """Only the first empty minute following a real trade may inherit its mark."""
        index = pd.date_range("2025-03-03", periods=4, freq="min", tz="UTC")
        tape = pd.DataFrame(
            {
                "trade_session": True,
                "contract": "H5",
                "session_end_date": "2025-03-03",
                "spot_close": [100.0, np.nan, np.nan, 102.0],
            },
            index=index,
        )
        signal_marks(tape, "spot")
        self.assertEqual(tape.spot_carried.tolist(), [False, True, False, False])
        self.assertEqual(tape.spot_signal_close.iloc[1], 100)
        self.assertTrue(np.isnan(tape.spot_signal_close.iloc[2]))
        self.assertTrue(tape.spot_close.iloc[1:3].isna().all())

    def test_contract_session_and_clock_gaps_break_the_carry(self):
        """A prior observation in another contract or trading interval is unusable."""
        index = pd.date_range("2025-03-03", periods=2, freq="min", tz="UTC")
        for field, second in (
            ("contract", "J5"),
            ("session_end_date", "2025-03-04"),
            ("trade_session", False),
            ("gap", 8),
        ):
            with self.subTest(field=field):
                tape = pd.DataFrame(
                    {
                        "trade_session": True,
                        "contract": "H5",
                        "session_end_date": "2025-03-03",
                        "future_close": [100.0, np.nan],
                    },
                    index=index,
                )
                if field == "gap":
                    tape.index = [index[0], index[0] + pd.Timedelta(minutes=second)]
                else:
                    tape.loc[index[1], field] = second
                signal_marks(tape, "future")
                self.assertFalse(tape.future_carried.iloc[-1])
                self.assertTrue(np.isnan(tape.future_signal_close.iloc[-1]))

    def test_invalid_prints_cannot_enter_the_market_tape(self):
        """Exercise finite prices, volume, OHLC relationships and unique minute keys."""
        idx = pd.date_range("2025-01-03", periods=2, freq="min", tz="UTC")
        base = pd.DataFrame(
            {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1.0},
            index=idx,
        )
        for col, value in (
            ("high", np.inf),
            ("low", np.nan),
            ("open", 103.0),
            ("volume", np.inf),
            ("volume", 0.0),
        ):
            with self.subTest(col=col, value=value):
                invalid = base.copy()
                invalid.loc[idx[0], col] = value
                with self.assertRaises(ValueError):
                    check_bars(invalid, "fixture")
        with self.assertRaises(ValueError):
            check_bars(pd.concat([base, base]), "fixture")
        pd.testing.assert_frame_equal(check_bars(base.iloc[::-1], "fixture"), base)

    def test_last_print_at_midnight_is_in_the_grid(self):
        """A partial file ending exactly at UTC midnight must retain its final trade."""
        stamp = pd.Timestamp("2025-03-04", tz="UTC")
        bars = {"H5": pd.DataFrame({"session_end_date": ["2025-03-04"]}, index=[stamp])}
        clock, _ = calendar_minutes(bars, [])
        self.assertTrue(clock.loc[stamp, "trade_session"])


class ContractChainTests(unittest.TestCase):
    """Verify contract choice and the signal-only price bridge across a roll."""

    def tape(self, missing_anchor=False):
        """Build three clearing dates with the next contract leading on day one."""
        dates = pd.date_range("2025-03-03", periods=3, freq="D")
        ends = {day: day.tz_localize("UTC") + pd.Timedelta(hours=22) for day in dates}
        idx = pd.DatetimeIndex([end - ONE for end in ends.values()])
        clock = pd.DataFrame({"session_end_date": dates}, index=idx)
        ids = dates.strftime("%Y-%m-%d")
        bars = {
            sym: pd.DataFrame({"session_end_date": ids, "volume": vols, "close": closes}, index=idx)
            for sym, vols, closes in (
                ("H5", [1, 20, 4], [100.0, 104.0, 103.0]),
                ("J5", [9, 2, 3], [103.0, 107.0, 106.0]),
            )
        }
        if missing_anchor:
            # Still a real prior-session volume, just no synchronous closing print.
            bars["J5"].index = idx.where(idx != idx[0], idx[0] - ONE)
        meta = pd.DataFrame(
            {
                "first_trade_date": ["2024-01-01"] * 2,
                "last_trade_date": ["2025-03-28", "2025-04-25"],
            },
            index=["H5", "J5"],
        )
        return meta, bars, clock, ends

    def test_roll_uses_previous_volume_and_synchronous_anchor(self):
        """Mutating today's volume can affect tomorrow's choice only."""
        meta, bars, clock, ends = self.tape()
        chain, rolls = contract_chain(meta, bars, clock, ends)
        self.assertEqual(chain.contract.tolist(), ["H5", "J5", "H5"])
        self.assertEqual(chain.signal_offset.tolist(), [0.0, -3.0, 0.0])
        self.assertTrue(rolls.linked.all())
        bars["J5"].iloc[1, bars["J5"].columns.get_loc("volume")] = 10000
        updated, _ = contract_chain(meta, bars, clock, ends)
        self.assertEqual(updated.contract.tolist(), ["H5", "J5", "J5"])

    def test_unpriced_bridge_starts_a_new_segment(self):
        """The price of a different minute cannot manufacture a roll adjustment."""
        chain, rolls = contract_chain(*self.tape(missing_anchor=True))
        self.assertFalse(rolls.linked.iloc[0])
        self.assertEqual(chain.signal_segment_id.tolist(), [1, 2, 2])
        self.assertEqual(chain.signal_offset.iloc[1], 0)
