"""Accept offline, already acquired feed partitions before any numerical replay work starts."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.register_reference_calendar import register_reference_calendar
from .activities.register_coinbase_months import register_coinbase_months
from .activities.register_mbt_partitions import register_mbt_partitions


RAW_DATA_WORKFLOW = Workflow(
    "raw_data",
    (
        Activity("register_reference_calendar", register_reference_calendar, requires_native=False),
        Activity("register_coinbase_months", register_coinbase_months, requires_native=False),
        Activity("register_mbt_partitions", register_mbt_partitions, requires_native=False),
    ),
)
