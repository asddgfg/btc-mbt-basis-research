"""Normalize each leg independently before calculating session labels or joining prices."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.normalize_coinbase_minutes import normalize_coinbase_minutes
from .activities.normalize_mbt_outrights import normalize_mbt_outrights


DATA_CLEANING_WORKFLOW = Workflow(
    "data_cleaning",
    (
        Activity("normalize_coinbase_minutes", normalize_coinbase_minutes),
        Activity("normalize_mbt_outrights", normalize_mbt_outrights),
    ),
)
