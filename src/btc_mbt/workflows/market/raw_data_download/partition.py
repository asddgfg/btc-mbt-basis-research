"""Publish individual raw partitions and create stable, parameterized Activity IDs."""

import shutil


def publish_partition(ctx, name, network_writer=None):
    """Commit one output after the source read succeeds, preserving its provider provenance."""
    target = ctx.output / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".publishing")
    if ctx.source == "network" and network_writer is not None:
        provenance = network_writer(temporary)
    else:
        shutil.copyfile(ctx.registered / name, temporary)
        provenance = {"origin": "licensed_archive"}
    temporary.replace(target)
    ctx.observations[name.as_posix()] = provenance
    return [name.as_posix()]


def partition_id(name):
    """Derive the same restart identity used by the archived download receipts."""
    return name.as_posix().replace("/", "_").replace(".", "_").replace("-", "_").lower()
