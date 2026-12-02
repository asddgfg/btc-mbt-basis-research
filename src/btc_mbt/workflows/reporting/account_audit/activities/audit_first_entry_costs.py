"""Run the audit first entry costs activity."""


def audit_first_entry_costs(ctx):
    """Independently price the first entry under each cost assumption."""
    ctx.worker("cost_audit.py")
    return ["independent_first_entry_costs.csv"]
