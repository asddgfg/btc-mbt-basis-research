"""Join the two trade feeds, impose the registered cutoff and verify the physical tape."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.align_spot_and_futures import align_spot_and_futures
from .activities.certify_cutoff_and_prices import certify_cutoff_and_prices


PAIRED_MARKET_WORKFLOW = Workflow(
    "paired_market",
    (
        Activity("align_spot_and_futures", align_spot_and_futures),
        Activity("certify_cutoff_and_prices", certify_cutoff_and_prices),
    ),
)
