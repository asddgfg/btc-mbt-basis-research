"""Content seals for the policies admitted to forward replay."""

from btc_mbt.utils.artifacts import sha256_file


POLICIES = {
    "arbitrage": "arb/frozen_2025.json",
    "replacement": "long/outputs/btc_forward_2026/selection_from_2025.json",
}


def verify_frozen(ctx):
    """Recheck the seal before and after each independently resumable held-out replay."""
    seal = ctx.read("frozen_policies.json")
    for key, path in POLICIES.items():
        if seal[key] != sha256_file(ctx.artifact(path)):
            raise ValueError(f"Frozen {key} policy changed after selection")
    return seal
