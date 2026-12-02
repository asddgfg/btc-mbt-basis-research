"""The BTC research protocol, from registered inputs to frozen out-of-sample ledgers."""

from ..definition import Workflow, WorkflowGraph
from ..market import MARKET_WORKFLOW
from ..models import FIT_WORKFLOW
from ..reporting import RECONCILE_WORKFLOW
from ..strategies import FREEZE_WORKFLOW, REPLAY_WORKFLOW, SELECT_WORKFLOW

RESEARCH_WORKFLOW = Workflow(
    "btc_mbt_research",
    (
        MARKET_WORKFLOW,
        FIT_WORKFLOW,
        SELECT_WORKFLOW,
        FREEZE_WORKFLOW,
        REPLAY_WORKFLOW,
        RECONCILE_WORKFLOW,
    ),
)
RESEARCH_GRAPH = WorkflowGraph(RESEARCH_WORKFLOW)
