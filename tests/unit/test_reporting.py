"""Focused regression tests for time alignment, invalid financial data and failed writes."""

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from btc_mbt.reporting.monthly import (
    ReferenceLedgers,
    amount,
    monthly_rows,
    period_summary,
    strategy_columns,
)
from btc_mbt.utils.artifacts import atomic_text, read_json, sha256_file, write_json


class ReportingTests(unittest.TestCase):
    """Cover failures that could otherwise turn bad research data into plausible zero P&L."""

    def test_missing_and_duplicate_months_are_rejected(self):
        """An extra copy of January cannot substitute for a missing February."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.csv"
            path.write_text("month,x\n2025-01,4\n2025-01,5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                monthly_rows(path, ("2025-01", "2025-02"))

    def test_nonfinite_pnl_rejected(self):
        """The historical decimal-to-cent comparison is undefined for NaN and infinity."""
        for number in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(number=number), self.assertRaises(ValueError):
                amount({"month": "2025-03", "pnl": number}, "pnl")

    def test_zero_trade_proof_refuses_threshold_equality(self):
        """An exact one-basis-point opportunity invalidates an inferred empty account."""
        gate = {"eligible_before_innovation": "0", "best_net_bp": "1", "month": "2026-02"}
        refs = ReferenceLedgers({}, {"2026-02": gate}, {}, {})
        with self.assertRaisesRegex(ValueError, "2026-02"):
            refs.reference_month("2026-02")

    def test_summarizes_usd_difference_before_rounding(self):
        """An exact half-cent is material even when ledger entries display two decimals."""
        rows = [
            dict(
                month="2025-04",
                sample="IS",
                **strategy_columns("arb", Decimal("100"), Decimal("99.995"), 2),
            )
        ]
        report = period_summary(rows, "IS", "arb")
        self.assertEqual(report["differing_at_cent"], ["2025-04"])
        self.assertEqual(report["max_abs_delta_usd"], "0.005")
        self.assertEqual(report["entries"], 2)

    def test_failed_export_preserves_previous_artifact(self):
        """Readers must continue seeing the previous receipt after an interrupted update."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            write_json(path, {"x": "費率"})
            original = sha256_file(path)
            with self.assertRaises(RuntimeError), atomic_text(path) as stream:
                stream.write("half")
                raise RuntimeError("interrupted")
            self.assertEqual(sha256_file(path), original)
            self.assertEqual(read_json(path), {"x": "費率"})
            self.assertEqual(list(path.parent.iterdir()), [path])
