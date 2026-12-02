"""Select the BTC strategies using the development-year candidate accounts only."""

from btc_mbt.workflows.definition import Workflow
from btc_mbt.workflows.strategies.monthly_signals.monthly_signals_workflow import (
    MONTHLY_SIGNALS_WORKFLOW,
)
from btc_mbt.workflows.strategies.candidate_ranking.candidate_ranking_workflow import (
    CANDIDATE_RANKING_WORKFLOW,
)
from btc_mbt.workflows.strategies.replacement_account.replacement_account_workflow import (
    REPLACEMENT_ACCOUNT_WORKFLOW,
)


SELECT_WORKFLOW = Workflow(
    "select", (REPLACEMENT_ACCOUNT_WORKFLOW, MONTHLY_SIGNALS_WORKFLOW, CANDIDATE_RANKING_WORKFLOW)
)
