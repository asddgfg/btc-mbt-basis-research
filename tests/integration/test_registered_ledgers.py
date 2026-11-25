"""Exercise the public reporting boundary on the archived BTC pair study."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from btc_mbt.reporting.monthly import reconcile


@unittest.skipUnless(
    os.environ.get("BTC_MBT_WORKSPACE"), "Set BTC_MBT_WORKSPACE to the registered research root"
)
class RegisteredLedgerTests(unittest.TestCase):
    """Protect month boundaries, cost attribution and the nonzero reduced-fee comparison."""

    def test_rebuild_monthly_reports_from_actual_account_ledgers(self):
        """Match every ledger month, including 2026-11 and the 2025 carried position."""
        workspace = Path(os.environ["BTC_MBT_WORKSPACE"])
        reference = workspace / "outputs"
        native = workspace / "work/full_rerun_20261125"
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            reconstructed = reconcile(native, reference, out)
            expected_csv = reference / "btc_mbt_full_rerun_20261125/monthly_comparison.csv"
            self.assertEqual(
                (out / "monthly_comparison.csv").read_bytes(), expected_csv.read_bytes()
            )
            expected = json.loads((native / "comparison.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(reconstructed, expected)
            self.assertEqual(len(reconstructed["monthly"]), 23)
            self.assertEqual(reconstructed["monthly"][-1]["month"], "2026-11")
            self.assertEqual(
                sum(row["legacy_entries"] for row in reconstructed["legacy"].values()), 9
            )
