"""Fit the registered estimators for one factor and deployment month."""

from btc_mbt.workflows.definition import Activity, Workflow
from functools import partial
from .activities.fit_estimators import train_vintage


def vintage_workflow(factor: str, vintage: str) -> Workflow:
    """Build the independently restartable training task for one model vintage."""
    return Workflow(
        vintage,
        (Activity("fit_estimators", partial(train_vintage, factor=factor, vintage=vintage)),),
    )
