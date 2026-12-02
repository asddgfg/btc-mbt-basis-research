"""Compose provider partition workflows from an already resolved feed inventory."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.seal_bundle import seal_bundle
from .coinbase.coinbase_workflow import coinbase_workflow
from .mbt.mbt_workflow import mbt_workflow
from .metadata.metadata_workflow import metadata_workflow


def download_definition(partitions: Mapping[str, Sequence[Path]], source: str) -> Workflow:
    """Plan the same restartable reference, spot-month and named-contract tasks used by execution."""
    if source not in {"archive", "network"}:
        raise ValueError("Source must be archive or network")
    children = (
        metadata_workflow(partitions["metadata"], source),
        coinbase_workflow(partitions["coinbase"]),
        mbt_workflow(partitions["mbt"]),
        Activity("seal_bundle", seal_bundle, requires_native=False),
    )
    return Workflow("raw_data_download", children)
