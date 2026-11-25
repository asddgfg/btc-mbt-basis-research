"""Specify OOS policies exclusively from the recorded 2025 in-sample comparison."""

import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs"
OLD = OUT / "btc_reselect_2025"
DEST = OUT / "btc_forward_2026"


def digest(path):
    """Fingerprint a 2025 selection artifact for the frozen forward policy."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Verify the tied 2025 candidates and publish the policy and its source digests."""
    with (OLD / "candidate_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    data = json.loads((OLD / "selection.json").read_text(encoding="utf8"))
    assert len(rows) == 57 and data["empirical_winner"] is None
    assert all(float(r["incremental_pnl_vs_95btc_usd"]) == 0 for r in rows)
    assert [s["representative_for_next_step"] for s in data["stages"]] == [
        "Roll_original",
        "ols",
        "0bp_full",
        "unrestricted",
        "unrestricted",
        "unrestricted",
    ]
    control = json.loads((OLD / "account/summary.json").read_text(encoding="utf8"))
    assert control["end_mbt"] == 0 and control["entries"] == 0
    policy = {
        "eligibility": "Retain near 100% of the BTC base directional exposure through long spot or long MBT; no short MBT overlay.",
        "score": "2025 fee-net incremental P&L relative to identically held BTC base (USD); BTC base P&L excluded.",
        "cases_in_2025": len(rows),
        "best_is_incremental_usd": 0.0,
        "winner": "no unique winner",
        "passive_tie_break": "hold BTC with no active trade, strategy P&L is zero by construction",
        "predeclared_active_oos_rule": "Roll_original + OLS, upper signed innovation > 0 and at/above past 20 CME-session 95th percentile on matched clock; same frozen price center as 2025, full entry, hurdle 0 bp above prospective round-trip costs, no optional wavelet, volatility standardization, HMM or historic profit permission. Close/roll per original rule.",
        "boundary": "Carry 2025 BTC base and cash forward; no pre-existing futures, no prior 30-day active or base spot turnover. Use prior sessions for January 2026 calibration.",
        "model_choice_in_oos": "none",
        "is_inputs_sha256": {
            p: digest(OLD / p)
            for p in ["selection.json", "candidate_results.csv", "account/summary.json"]
        },
    }
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "selection_from_2025.json").write_text(
        json.dumps(policy, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
