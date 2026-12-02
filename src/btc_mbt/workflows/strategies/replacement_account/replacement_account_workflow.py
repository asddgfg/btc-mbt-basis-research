"""Build the executable substitution account and its identical passive BTC benchmark."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.replay_development_account import replay_development_account


REPLACEMENT_ACCOUNT_WORKFLOW = Workflow(
    "replacement_account", (Activity("replay_development_account", replay_development_account),)
)
