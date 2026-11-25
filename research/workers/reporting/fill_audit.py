"""Locate the first changed order independently of the monthly NAV comparison."""

import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

RUN = Path(__file__).resolve().parent
OLD = RUN.parents[1] / "outputs"


def rows(path):
    """Read in submission order, preserving prices as decimals and UTC timestamps as text."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    """Reconcile each 2025 native account and bind the monthly baselines to their hashes."""
    output = {"fills": {}, "reference_sha256": {}}
    sources = [
        OLD / "btc_cv_metrics/stat_lower_gate_by_month.csv",
        OLD / "btc_reselect_2025/monthly.csv",
        OLD / "btc_forward_2026/upper/monthly_strategy_pnl.csv",
        OLD / "btc_forward_2026/selection_from_2025.json",
    ]
    for scenario in ("primary", "legacy"):
        baseline = OLD / "btc_extension_2025/pure" / scenario
        newdir = RUN / "arb/ledgers/2025" / scenario
        sources.extend(
            baseline / f for f in ("fills.csv", "monthly.csv", "trades.csv", "summary.json")
        )
        before, after = rows(baseline / "fills.csv"), rows(newdir / "fills.csv")
        diff = []
        max_abs = dict.fromkeys(
            ("quantity", "reference", "fill_price", "fee_usd", "slippage_usd"), Decimal(0)
        )
        for i, (old, new) in enumerate(zip(before, after)):
            key = [
                c for c in ("time", "side", "leg", "symbol", "phase", "kind") if old[c] != new[c]
            ]
            for field in max_abs:
                gap = abs(Decimal(old[field]) - Decimal(new[field]))
                max_abs[field] = max(max_abs[field], gap)
                if gap > Decimal("0.00000001"):
                    key.append(field)
            if key:
                diff.append(
                    {
                        "order": i + 1,
                        "fields": key,
                        "original_utc": old["time"],
                        "rerun_utc": new["time"],
                    }
                )
        output["fills"][scenario] = {
            "old_count": len(before),
            "new_count": len(after),
            "unpaired_fills": abs(len(before) - len(after)),
            "differing_paired_fills": len(diff),
            "first_difference": diff[0] if diff else None,
            "max_abs_paired_difference": {k: str(v) for k, v in max_abs.items()},
        }
    for p in sources:
        output["reference_sha256"][p.relative_to(OLD).as_posix()] = hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
    (RUN / "fill_reconciliation.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["fills"], indent=2))


if __name__ == "__main__":
    main()
