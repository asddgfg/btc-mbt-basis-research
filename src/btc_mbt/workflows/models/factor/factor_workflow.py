"""Order one factor's train-and-deploy vintages."""

from btc_mbt.workflows.definition import Workflow
from btc_mbt.workflows.models.universe import VINTAGES
from btc_mbt.workflows.models.vintage.vintage_workflow import vintage_workflow


def factor_workflow(factor: str) -> Workflow:
    """Keep deployment months serial for a given feature specification."""
    return Workflow(factor, tuple(vintage_workflow(factor, month) for month in VINTAGES))
