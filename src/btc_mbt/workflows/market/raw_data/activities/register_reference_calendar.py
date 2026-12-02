"""Register the dated instrument universe, trading schedule and vendor coverage evidence."""

from .._registration import register_partitions


def register_reference_calendar(ctx):
    """Register the dated instrument universe, trading schedule and vendor coverage evidence."""
    return register_partitions(ctx, "metadata")
