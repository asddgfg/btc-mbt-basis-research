"""Verify staged licensed partitions against their immutable input inventory."""

from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from ..utils.raw_inventory import BTC, expected_partitions


def register_partitions(ctx, provider):
    """Confirm each staged input against the immutable run inventory and attest its origin."""
    names = expected_partitions(ctx.bitcoin)[provider]
    sealed = read_json(ctx.runtime / "input_inventory.json")
    stage = {}
    for name in names:
        expected = sealed[(BTC / name).as_posix()]
        if sha256_file(ctx.bitcoin / name) != expected:
            raise ValueError(
                f"Staged {provider} partition differs from its input inventory: {name}"
            )
        stage[name.as_posix()] = expected
    relative = f"market/raw/{provider}.json"
    write_json(ctx.study / relative, {"provider": provider, "files": stage})
    return [relative]
