"""Dispatch a single pinned native operation to its owning Activity module."""

import argparse
from pathlib import Path
from btc_mbt.workflows.market.data_cleaning.activities.normalize_coinbase_minutes import clean_spot
from btc_mbt.workflows.market.data_cleaning.activities.normalize_mbt_outrights import clean_futures
from btc_mbt.workflows.market.contract_roll.activities.verify_daily_coverage import audit_coverage
from btc_mbt.workflows.market.contract_roll.activities.build_clearing_calendar import calendar
from btc_mbt.workflows.market.contract_roll.activities.select_contracts_and_bridges import (
    roll_chain,
)
from btc_mbt.workflows.market.paired_market.activities.align_spot_and_futures import pair
from btc_mbt.workflows.market.paired_market.activities.certify_cutoff_and_prices import (
    certify_roll_ledger,
)


OPERATIONS = {
    "clean-spot": clean_spot,
    "clean-futures": clean_futures,
    "audit-coverage": audit_coverage,
    "calendar": calendar,
    "roll-chain": roll_chain,
    "pair": pair,
    "certify-roll-ledger": certify_roll_ledger,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=OPERATIONS)
    parser.add_argument("study", type=Path)
    parser.add_argument("bitcoin", type=Path)
    args = parser.parse_args()
    OPERATIONS[args.operation](args.study, args.bitcoin)
