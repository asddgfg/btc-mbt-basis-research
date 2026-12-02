"""Schedule registered mbt partitions."""

from functools import partial

from btc_mbt.workflows.definition import Activity, Workflow
from ..partition import partition_id
from .activities.download_futures_contract import download_futures_contract


def mbt_workflow(names):
    """Fan out by immutable partition name, keeping each task individually resumable."""
    return Workflow(
        "mbt",
        tuple(
            Activity(
                partition_id(name),
                partial(download_futures_contract, name=name),
                requires_native=False,
            )
            for name in names
        ),
    )
