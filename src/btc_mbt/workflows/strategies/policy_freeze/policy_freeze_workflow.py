"""Register both 2025 policies and their development-only provenance before 2026 replay."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.register_replacement_policy import register_replacement_policy
from .activities.validate_and_seal_policies import seal_policies


FREEZE_WORKFLOW = Workflow(
    "freeze",
    (
        Activity("register_replacement_policy", register_replacement_policy),
        Activity("validate_and_seal_policies", seal_policies),
    ),
)
