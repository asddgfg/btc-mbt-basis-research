"""Run each independently frozen strategy on the unseen 2026 market tape."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.replay_frozen_arbitrage import replay_arbitrage
from .activities.replay_frozen_replacement import replay_replacement


REPLAY_WORKFLOW = Workflow(
    "replay",
    (
        Activity("replay_frozen_arbitrage", replay_arbitrage),
        Activity("replay_frozen_replacement", replay_replacement),
    ),
)
