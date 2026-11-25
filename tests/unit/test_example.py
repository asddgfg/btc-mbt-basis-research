"""An offline exercise of the public cost gate and ledger."""

import unittest

from btc_mbt.example import cost_gate_demo


class ExampleTests(unittest.TestCase):
    """Catch sign, multiplier, turnover tier and double-counted slippage regressions."""

    def test_one_qualifying_pair_reconciles(self):
        """The two 0.1 BTC legs close flat after one signal clears costs."""
        report = cost_gate_demo()
        self.assertEqual([q["clears_cost_plus_1bp"] for q in report["checks"]], [False, True])
        self.assertEqual(report["leg_fills"], 4)
        self.assertEqual((report["end_btc"], report["end_mbt_contracts"]), (0.0, 0))
        self.assertEqual(report["gross_usd"], 200.00)
        self.assertEqual(report["fees_usd"], 104.28)
        self.assertAlmostEqual(
            report["net_usd"], 200.00 - 104.28 - report["slippage_usd"], places=2
        )
