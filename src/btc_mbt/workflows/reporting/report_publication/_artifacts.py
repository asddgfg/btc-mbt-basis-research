"""Names and atomic publication of reconciliation artifacts."""

import shutil

MONTHLY_CSV = "monthly_comparison.csv"
REPORT_FILES = (
    "comparison.json",
    "fill_reconciliation.json",
    "independent_first_entry_costs.csv",
    "frozen_policies.json",
)


def atomic_copy(source, destination):
    """Expose a complete output to readers only after copying all its bytes."""
    pending = destination.with_suffix(destination.suffix + ".partial")
    shutil.copyfile(source, pending)
    pending.replace(destination)
