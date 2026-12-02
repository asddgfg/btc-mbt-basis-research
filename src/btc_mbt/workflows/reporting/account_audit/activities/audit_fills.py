"""Run the audit fills activity."""


def audit_fills(ctx):
    """Compare ordered fills at the individual leg level under matching fee calendars."""
    ctx.worker("fill_audit.py")
    return ["fill_reconciliation.json"]
