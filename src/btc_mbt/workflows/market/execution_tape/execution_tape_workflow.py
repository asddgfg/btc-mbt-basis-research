"""Build liquidity estimates and an executable price clock from certified monthly pairs."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.estimate_liquidity import estimate_liquidity
from .activities.build_executable_market import build_executable_market


EXECUTION_TAPE_WORKFLOW = Workflow(
    "execution_tape",
    (
        Activity("estimate_liquidity", estimate_liquidity),
        Activity("build_executable_market", build_executable_market),
    ),
)
