"""Schedule independent factor families with bounded parallelism."""

from btc_mbt.workflows.definition import Workflow
from btc_mbt.workflows.models.universe import FACTORS
from btc_mbt.workflows.models.factor.factor_workflow import factor_workflow


FIT_FACTORS_WORKFLOW = Workflow(
    "fit_factors", tuple(factor_workflow(factor) for factor in FACTORS), max_concurrency=3
)
