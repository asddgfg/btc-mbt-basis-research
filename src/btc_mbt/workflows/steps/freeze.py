"""Seal both selections before the first held-out execution."""

from btc_mbt.utils.artifacts import sha256_file, write_json

POLICIES = {
    "arbitrage": "arb/frozen_2025.json",
    "replacement": "long/outputs/btc_forward_2026/selection_from_2025.json",
}


def freeze_policies(ctx):
    """Bind the actual development scorecards and the two policy files to a single receipt."""
    ctx.worker("long/rerun.py", "freeze-selected")
    lower = ctx.read(POLICIES["arbitrage"])
    upper = ctx.read(POLICIES["replacement"])
    if lower["selection_year"] != 2025 or not lower["source_end"].startswith("2025-12-31"):
        raise ValueError("Arbitrage training boundary is outside the development period")
    scores = {
        "selection_sha": "primary_candidates.csv",
        "stage_scores_sha": "primary_selection_by_stage.csv",
        "tie_registration_sha": "tie_break_2025.json",
    }
    for key, name in scores.items():
        if lower[key] != sha256_file(ctx.study / "arb" / name):
            raise ValueError(f"Arbitrage scorecard changed: {name}")
    for name, expected in upper["is_inputs_sha256"].items():
        if expected != sha256_file(ctx.study / "long/outputs/btc_reselect_2025" / name):
            raise ValueError(f"Replacement scorecard changed: {name}")
    digests = {k: sha256_file(ctx.study / p) for k, p in POLICIES.items()}
    if (ctx.study / "long/freeze.sha256").read_text().strip() != digests["replacement"]:
        raise ValueError("Replacement freeze receipt does not identify the current policy")
    write_json(ctx.study / "frozen_policies.json", digests)
    return ["frozen_policies.json", *POLICIES.values()]


def verify_frozen(ctx):
    """Check persisted development decisions immediately before and after forward trading."""
    seal = ctx.read("frozen_policies.json")
    for key, path in POLICIES.items():
        if seal[key] != sha256_file(ctx.study / path):
            raise ValueError(f"Frozen {key} policy changed after selection")
    return seal
