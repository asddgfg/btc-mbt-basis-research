"""Check native report outputs survive the activity and publication boundaries unchanged."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from btc_mbt.workflows.reporting.report_publication.activities.publish_reports import (
    publish_reports,
)
from btc_mbt.workflows.reporting.report_publication.activities.reconcile_monthly_returns import (
    reconcile_monthly_returns,
)
from btc_mbt.workflows.runtime import RunContext


class PublicationActivitiesTests(unittest.TestCase):
    def test_publish_preserves_monthly_csv_and_each_sealed_audit(self):
        """Exercise both activity handoffs using native CSV line endings and roll-audit bytes."""
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            ctx = RunContext(run, run)
            ctx.study.mkdir(parents=True)
            native = ctx.runtime / "outputs/btc_mbt_full_rerun_20261125/monthly_comparison.csv"
            native.parent.mkdir(parents=True)
            original = {
                "monthly_comparison.csv": b"month,arb_new_usd\r\n2025-01,-1.32\r\n",
                "comparison.json": b'{"months": 1}\n',
                "fill_reconciliation.json": b'{"fills": 2}\n',
                "independent_first_entry_costs.csv": b"leg,usd\r\nspot,1.23\r\n",
                "frozen_policies.json": b'{"frozen": true}\n',
            }
            for filename, payload in original.items():
                target = native if filename == native.name else ctx.artifact(filename)
                target.write_bytes(payload)
            with patch.object(RunContext, "worker", autospec=True) as compare:
                self.assertEqual(reconcile_monthly_returns(ctx), [native.name, "comparison.json"])
                compare.assert_called_once_with(ctx, "compare.py")
            expected = {f"results/{name}": data for name, data in original.items()}
            actual = {name: ctx.artifact(name).read_bytes() for name in publish_reports(ctx)}
            self.assertEqual(actual, expected)
            self.assertFalse(list((run / "results").glob("*.partial")))
