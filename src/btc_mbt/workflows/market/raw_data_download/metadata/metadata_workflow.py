"""Schedule registered metadata partitions."""

from functools import partial

from btc_mbt.workflows.definition import Activity, Workflow
from ..partition import partition_id
from .activities.import_reference import import_reference


def metadata_workflow(names, source):
    """Fan out by immutable partition name, keeping each task individually resumable."""
    return Workflow(
        "metadata",
        tuple(
            Activity(
                partition_id(name), partial(import_reference, name=name), requires_native=False
            )
            for name in names
            if source != "network" or name.as_posix() != "combined/coverage.json"
        ),
    )
