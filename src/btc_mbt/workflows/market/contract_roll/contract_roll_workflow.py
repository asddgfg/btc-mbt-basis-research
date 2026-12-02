"""Build the causal CME clearing clock and the tradable named-contract roll chain."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.verify_daily_coverage import verify_daily_coverage
from .activities.build_clearing_calendar import build_clearing_calendar
from .activities.select_contracts_and_bridges import select_contracts_and_bridges


CONTRACT_ROLL_WORKFLOW = Workflow(
    "contract_roll",
    (
        Activity("verify_daily_coverage", verify_daily_coverage),
        Activity("build_clearing_calendar", build_clearing_calendar),
        Activity("select_contracts_and_bridges", select_contracts_and_bridges),
    ),
)
