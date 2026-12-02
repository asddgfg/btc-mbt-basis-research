"""Coordinate registered raw inputs, minute cleaning, market construction and liquidity."""

from btc_mbt.workflows.definition import Workflow

from .contract_roll.contract_roll_workflow import CONTRACT_ROLL_WORKFLOW
from .data_cleaning.data_cleaning_workflow import DATA_CLEANING_WORKFLOW
from .execution_tape.execution_tape_workflow import EXECUTION_TAPE_WORKFLOW
from .paired_market.paired_market_workflow import PAIRED_MARKET_WORKFLOW
from .raw_data.raw_data_workflow import RAW_DATA_WORKFLOW

MARKET_WORKFLOW = Workflow(
    "market",
    (
        RAW_DATA_WORKFLOW,
        DATA_CLEANING_WORKFLOW,
        CONTRACT_ROLL_WORKFLOW,
        PAIRED_MARKET_WORKFLOW,
        EXECUTION_TAPE_WORKFLOW,
    ),
)
