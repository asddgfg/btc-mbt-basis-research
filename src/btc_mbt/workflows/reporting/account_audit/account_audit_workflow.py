"""Audit the development and forward accounts against their original research records."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.audit_replacement_account import audit_replacement_account
from .activities.audit_first_entry_costs import audit_first_entry_costs
from .activities.audit_fills import audit_fills


ACCOUNT_AUDIT_WORKFLOW = Workflow(
    "account_audit",
    (
        Activity("audit_replacement_account", audit_replacement_account),
        Activity("audit_first_entry_costs", audit_first_entry_costs),
        Activity("audit_fills", audit_fills),
    ),
)
