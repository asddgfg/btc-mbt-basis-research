"""Schedule registered coinbase partitions."""

from functools import partial

from btc_mbt.workflows.definition import Activity, Workflow
from ..partition import partition_id
from .activities.download_spot_month import download_spot_month


def coinbase_workflow(names):
    """Fan out by immutable partition name, keeping each task individually resumable."""
    return Workflow(
        "coinbase",
        tuple(
            Activity(
                partition_id(name), partial(download_spot_month, name=name), requires_native=False
            )
            for name in names
        ),
    )
