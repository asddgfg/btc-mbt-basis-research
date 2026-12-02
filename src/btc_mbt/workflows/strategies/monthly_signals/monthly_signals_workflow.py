"""Calibrate development signals in chronological deployment-month order."""

from btc_mbt.workflows.definition import Workflow
from btc_mbt.workflows.models.universe import VINTAGES
from btc_mbt.workflows.strategies.monthly_signal.monthly_signal_workflow import (
    monthly_signal_workflow,
)


MONTHLY_SIGNALS_WORKFLOW = Workflow(
    "monthly_signals", tuple(monthly_signal_workflow(month) for month in VINTAGES)
)
