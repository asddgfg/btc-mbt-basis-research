"""Funded 95%-BTC replacement and combined accounts on the selected 1-minute signals."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
BTC = WORK / "btc_mbt_2025_2026"
ROLL = BTC / "improved_pdf_retest/stage2/roll_until_return"
sys.path.insert(0, str(WORK / "eth_component_selection"))
from signals import np, pd

sys.path[:0] = [str(ROLL), str(BTC / "generated"), str(HERE)]
from _mbt_planner import plan_target, plan_entry
from fees import Fees

from btc_mbt.accounting.fees import CalendarFees
from btc_mbt.accounting.ledger import BUDGET, BUFFER, CAPITAL, LOT, MARGIN, FundedLedger
from btc_mbt.execution.pricing import MULT, adverse, coverage
from btc_mbt.execution.replay import replay_account


class Ledger(FundedLedger):
    """Wire the production MBT planners to the funded ledger used by archived scripts."""

    def __init__(self, scenario, mode="replacement", *, fee_type=None):
        """Initialize the historical account signature, optionally injecting a dated tariff."""
        fee_book = (Fees if fee_type is None else fee_type)(scenario)
        super().__init__(
            fee_book, mode, target_planner=plan_target, entry_planner=plan_entry
        )


def run(
    t, book, signals, mode, scenario, dest, *, fee_type=None, expected_sessions=254
):
    """Replay the original 2025 research window or an explicitly supplied clearing period."""
    account = Ledger(scenario, mode, fee_type=fee_type)
    stats = replay_account(
        t, book, signals, mode, account, dest, expected_sessions=expected_sessions
    )
    print(mode, scenario, stats, flush=True)
    return stats


def main():
    """Run the selected CLI account modes and fee cases against the aligned signal tape."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["pure", "replacement", "combined", "benchmark95"],
        nargs="+",
        default=["replacement"],
    )
    ap.add_argument(
        "--scenario",
        choices=["legacy", "primary"],
        nargs="+",
        default=["legacy", "primary"],
    )
    a = ap.parse_args()
    import original_adapter

    t, book = original_adapter.market_inputs()
    sig = pd.read_parquet(HERE / "signals.parquet")
    for mode in a.mode:
        for scenario in a.scenario:
            parent = {
                "replacement": "long",
                "combined": "combined",
                "benchmark95": "benchmark95",
                "pure": "pure",
            }[mode]
            run(
                t,
                book,
                sig,
                mode,
                scenario,
                ROOT / "outputs/btc_extension_2025" / parent / scenario,
            )


if __name__ == "__main__":
    main()
