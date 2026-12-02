"""Bind exact scored inputs and dated policies to one content-hashed freeze receipt."""

from btc_mbt.utils.artifacts import sha256_file, write_json
from btc_mbt.workflows.strategies.policy_freeze.seals import POLICIES


def seal_policies(ctx):
    """Bind exact scored inputs and dated policies to one content-hashed freeze receipt."""
    lower = ctx.read(POLICIES["arbitrage"])
    upper = ctx.read(POLICIES["replacement"])
    if lower["selection_year"] != 2025 or not lower["source_end"].startswith("2025-12-31"):
        raise ValueError("Arbitrage training boundary is outside the development period")
    lower_scores = {
        "selection_sha": "primary_candidates.csv",
        "stage_scores_sha": "primary_selection_by_stage.csv",
        "tie_registration_sha": "tie_break_2025.json",
    }
    for key, name in lower_scores.items():
        if lower[key] != sha256_file(ctx.artifact(f"arb/{name}")):
            raise ValueError(f"Arbitrage scorecard changed: {name}")
    for name, expected in upper["is_inputs_sha256"].items():
        if expected != sha256_file(ctx.artifact(f"long/outputs/btc_reselect_2025/{name}")):
            raise ValueError(f"Replacement scorecard changed: {name}")
    digests = {key: sha256_file(ctx.artifact(path)) for key, path in POLICIES.items()}
    if (
        ctx.artifact("long/freeze.sha256").read_text(encoding="ascii").strip()
        != digests["replacement"]
    ):
        raise ValueError("Replacement freeze receipt does not identify the current policy")
    write_json(ctx.artifact("frozen_policies.json"), digests)
    return ["frozen_policies.json", *POLICIES.values()]
