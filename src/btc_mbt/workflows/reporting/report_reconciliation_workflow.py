"""Require independent account audits before exposing the final monthly comparison."""

from btc_mbt.workflows.definition import Workflow
from .account_audit.account_audit_workflow import ACCOUNT_AUDIT_WORKFLOW
from .report_publication.report_publication_workflow import REPORT_PUBLICATION_WORKFLOW

RECONCILE_WORKFLOW = Workflow("reconcile", (ACCOUNT_AUDIT_WORKFLOW, REPORT_PUBLICATION_WORKFLOW))
