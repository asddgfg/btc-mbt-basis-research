"""Acquire a single metadata partition for the registered market study."""

from ...partition import publish_partition


def import_reference(ctx, name):
    """Stage one dated calendar or contract catalog from the licensed reference bundle."""
    return publish_partition(ctx, name)
