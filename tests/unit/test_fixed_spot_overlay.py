"""Exercise the public four-file interface, actual quote clock and signed futures cash ledger."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from btc_mbt.execution.fixed_spot_overlay import load_market, run_additive


def make_inputs(folder, gaps, *, late_spot=(), rollover=None):
    """Build two distinct named contracts and a legal 2025 CME-day fixture with gapped quotes."""
    root = Path(folder)
    count = len(gaps)
    clock = pd.date_range("2025-03-03 15:00", periods=count, freq="3min")
    old = np.full(count, 100_000.0)
    new = np.full(count, 80_000.0)
    active = np.repeat("MBTH5", count)
    named_prices = old
    if rollover is not None:
        active[rollover:] = "MBTJ5"
        old[rollover:] = 50_000.0
        new[rollover + 1 :] = 15_000.0
        named_prices = np.where(active == "MBTH5", old, new)
    spot = named_prices * np.exp(gaps)
    if rollover is not None:
        # Preserve the excursion after its center is rebased to the new delivery.
        spot[rollover] = 60_000.0
        spot[rollover + 1 :] = 16_000.0
    spot[list(late_spot)] = np.nan
    eligible = np.arange(count) == 0
    tape = pd.DataFrame(
        {
            "available_at": clock,
            "date": clock.normalize(),
            "contract": active,
            "can_enter": eligible,
            "spot": spot,
            "future": named_prices,
            "upper_event": 1,
            "upper_beta": 1.0,
            "upper_center": 0.0,
            "upper_room_bp": 5_000 * np.asarray(gaps),
        }
    )
    physical = pd.DataFrame(
        {
            "available_at": clock,
            "decision_open": True,
            "trade_session": True,
            "etf_open": spot,
            "etf_close": spot,
        }
    )
    tape.to_parquet(root / "tape.parquet", index=False)
    physical.to_parquet(root / "physical.parquet", index=False)
    (root / "contracts.json").write_text(
        json.dumps(
            {
                "contracts": [
                    {"contract": "MBTH5", "last_trade_date": "2025-03-28"},
                    {"contract": "MBTJ5", "last_trade_date": "2025-04-25"},
                ]
            }
        ),
        encoding="utf8",
    )
    for contract, prices in (("MBTH5", old), ("MBTJ5", new)):
        pd.DataFrame(
            {"time": clock - pd.Timedelta(minutes=1), "volume": 1, "open": prices, "close": prices}
        ).to_csv(root / f"{contract}.csv.gz", index=False)
    paths = dict(
        year=2025,
        execution_tape=root / "tape.parquet",
        physical_minutes=root / "physical.parquet",
        contracts_file=root / "contracts.json",
        bars_dir=root,
    )
    return paths, pd.Series(eligible, index=clock)


class FixedBTCOverlayTests(unittest.TestCase):
    """Check that market ingestion, staged events and financing reach the same executable ledger."""

    def test_external_funding_survives_roll_and_large_cash_loss(self):
        """A full 20-lot roll at unequal prices and huge losses must remain executable."""
        with tempfile.TemporaryDirectory() as folder:
            paths, alarm = make_inputs(folder, [0.01, 0.02, 0.02, 0.02], rollover=1)
            market = load_market(**paths)
            result = run_additive(market, alarm)
        summary, fills = result["summary"], result["fills"]
        self.assertEqual(fills["kind"].tolist(), ["entry", "roll_close", "roll_open", "terminal"])
        self.assertEqual(fills["lots"].tolist(), [20, -20, 20, -20])
        self.assertEqual(fills["reference_usd"].tolist(), [100000.0, 50000.0, 80000.0, 15000.0])
        self.assertEqual(fills["contract"].tolist(), ["MBTH5", "MBTH5", "MBTJ5", "MBTJ5"])
        self.assertAlmostEqual(summary["net_usd"], -230_000 - 80 * (2.02 + 0.5))
        self.assertAlmostEqual(summary["gross_usd"], -230_000.0)
        self.assertEqual(summary["margin_exits"], 0)
        self.assertEqual(summary["end_contracts"], 0)
        self.assertEqual(summary["initial_cash_usd"], 0)
        self.assertTrue(result["monthly"]["spot_btc"].eq(2).all())
        self.assertGreaterEqual(summary["peak_cash_call_usd"], -summary["net_usd"] - 1e-7)

    def test_one_lot_spread_parent_waits_for_tenth_level(self):
        """The order triggers on the initial gap and executes at the later expanded gap."""
        with tempfile.TemporaryDirectory() as folder:
            paths, alarm = make_inputs(folder, [0.01, 0.015, 0.005, 0.018, 0.021, 0.0, 0.0])
            result = run_additive(load_market(**paths), alarm, sizing="spread10", lot_cap=1)
        self.assertEqual(result["fills"]["kind"].tolist(), ["entry", "center"])
        self.assertEqual(result["trades"]["signal_time"].iat[0], alarm.index[0])
        self.assertEqual(result["trades"]["entry_time"].iat[0], alarm.index[4])
        self.assertAlmostEqual(result["summary"]["net_usd"], -2 * (2.02 + 0.5))

    def test_one_lot_twap_counts_joint_fresh_quotes(self):
        """Gaps in the clock and missing Coinbase quotes do not advance the executable TWAP."""
        with tempfile.TemporaryDirectory() as folder:
            paths, alarm = make_inputs(folder, [0.01] * 15 + [0.0, 0.0], late_spot=(2, 4, 8, 9))
            result = run_additive(load_market(**paths), alarm, sizing="twap10", lot_cap=1)
        self.assertEqual(result["trades"]["entry_time"].iat[0], alarm.index[13])
        self.assertEqual(result["fills"]["kind"].tolist(), ["entry", "center"])

    def test_only_confirmed_trades_create_fills(self):
        """A carried named price or a quiet CME minute cannot qualify as an entry."""
        with tempfile.TemporaryDirectory() as folder:
            paths, alarm = make_inputs(folder, [0.01, 0.01, 0.0])
            future = Path(folder) / "MBTH5.csv.gz"
            bars = pd.read_csv(future)
            bars.loc[0, "volume"] = 0
            bars.to_csv(future, index=False)
            with self.assertRaisesRegex(ValueError, "Eligible execution prices"):
                load_market(**paths)

    def test_no_funding_and_no_alarm_each_leave_a_flat_ledger(self):
        """A spot holding alone cannot fund a finite-budget futures order."""
        with tempfile.TemporaryDirectory() as folder:
            paths, alarm = make_inputs(folder, [0.01, 0.02, 0.0])
            market = load_market(**paths)
            for result in (
                run_additive(market, alarm, cash_usd=0.0, unlimited_funding=False),
                run_additive(market, alarm & False),
            ):
                self.assertEqual(result["summary"]["net_usd"], 0.0)
                self.assertEqual(result["summary"]["entries"], 0)
                self.assertEqual(result["fills"]["time_utc"].size, 0)
            with self.assertRaisesRegex(ValueError, "boolean"):
                run_additive(market, [None, True, False])


if __name__ == "__main__":
    unittest.main()
