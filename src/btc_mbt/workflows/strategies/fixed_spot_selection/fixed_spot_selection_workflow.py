"""Registered ordered selection workflow for an externally funded BTC futures overlay."""
from functools import partial

from btc_mbt.workflows.definition import Activity, Workflow, WorkflowGraph
from .activities.rank_core import rank_core
from .activities.rank_entry import rank_entry
from .activities.rank_optional import rank_optional
from .activities.seal_selection import seal_selection


SELECTION_GRAPH = WorkflowGraph(Workflow("fixed_spot_selection",(
    Activity("rank_core", rank_core), Activity("rank_entry", rank_entry),
    Activity("rank_wavelet", partial(rank_optional,stage="wavelet",key="wave")),
    Activity("rank_scale", partial(rank_optional,stage="scale",key="scale")),
    Activity("rank_hmm", partial(rank_optional,stage="hmm",key="hmm")), Activity("seal_selection",seal_selection),
)))
