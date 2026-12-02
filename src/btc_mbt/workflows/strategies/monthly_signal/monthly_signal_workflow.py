"""Calibrate independent lower and upper tail signals using one development vintage."""

from functools import partial
from btc_mbt.workflows.definition import Activity, Workflow
from .activities.calibrate_arbitrage_signals import arbitrage_signals
from .activities.calibrate_replacement_signals import replacement_signals


def monthly_signal_workflow(month):
    """Give each strategy/month pair its own recovery point and immutable artifacts."""
    return Workflow(
        month,
        (
            Activity("calibrate_arbitrage_signals", partial(arbitrage_signals, month=month)),
            Activity("calibrate_replacement_signals", partial(replacement_signals, month=month)),
        ),
    )
