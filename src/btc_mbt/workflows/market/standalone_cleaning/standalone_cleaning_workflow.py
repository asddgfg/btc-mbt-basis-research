"""Compose independent raw-spot and futures cleaning with the shared market workflow."""

from btc_mbt.workflows.definition import Workflow, WorkflowGraph
from ..data_cleaning.data_cleaning_workflow import DATA_CLEANING_WORKFLOW


CLEANING_GRAPH = WorkflowGraph(Workflow("prepare_market_data", (DATA_CLEANING_WORKFLOW,)))
