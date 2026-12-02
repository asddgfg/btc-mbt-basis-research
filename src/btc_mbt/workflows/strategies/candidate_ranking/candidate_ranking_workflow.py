"""Score strategy candidates within the development period using registered tie breaks."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.rank_arbitrage_accounts import rank_arbitrage
from .activities.rank_replacement_accounts import rank_replacement


CANDIDATE_RANKING_WORKFLOW = Workflow(
    "candidate_ranking",
    (
        Activity("rank_arbitrage_accounts", rank_arbitrage),
        Activity("rank_replacement_accounts", rank_replacement),
    ),
)
