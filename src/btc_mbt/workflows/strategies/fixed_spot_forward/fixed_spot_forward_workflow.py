"""Two-stage verification and forward replay for the already-selected fixed-spot policy."""
from btc_mbt.workflows.definition import Activity, Workflow, WorkflowGraph
from .activities.verify_frozen_policy import verify_frozen_policy
from .activities.replay_frozen_policy import replay_frozen_policy

FORWARD_GRAPH = WorkflowGraph(Workflow("fixed_spot_forward",(
    Activity("verify_frozen_policy",verify_frozen_policy), Activity("replay_frozen_policy",replay_frozen_policy),
)))
