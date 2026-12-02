"""Compare 23 clearing months and publish the verified account reports."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.reconcile_monthly_returns import reconcile_monthly_returns
from .activities.publish_reports import publish_reports


REPORT_PUBLICATION_WORKFLOW = Workflow(
    "report_publication",
    (
        Activity("reconcile_monthly_returns", reconcile_monthly_returns),
        Activity("publish_reports", publish_reports),
    ),
)
