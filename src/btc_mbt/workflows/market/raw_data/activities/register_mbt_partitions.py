"""Register every named MBT minute archive, including thin and far-dated contracts."""

from .._registration import register_partitions


def register_mbt_partitions(ctx):
    """Register every named MBT minute archive, including thin and far-dated contracts."""
    return register_partitions(ctx, "mbt")
