"""Check the frozen selection and reconcile public P&L tables without market data."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / "reports" / "two_btc_overlay"


def read_rows(directory, filename):
    """Read study reports, including the byte-preserved historical candidate CSV."""
    with (directory / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check_amount(actual, expected, description):
    """Reconcile dollar amounts to half a cent, including float serialization error."""
    if not isclose(float(actual), float(expected), rel_tol=0, abs_tol=0.005):
        raise ValueError(f"{description}: {actual} disagrees with {expected}")


def verify_report(directory=REPORT):
    """Match each account to its monthly ledger and the common two-coin benchmark."""
    frozen = json.loads((directory / "frozen_additive.json").read_text(encoding="utf-8"))
    candidate_file = directory / "additive_development_candidates.csv"
    if hashlib.sha256(candidate_file.read_bytes()).hexdigest() != frozen["candidates_sha256"]:
        raise ValueError("Frozen recipe does not identify the supplied development ledger")
    candidates = read_rows(directory, candidate_file.name)
    stages = Counter(row["stage"] for row in candidates)
    if stages != {"liquidity_estimator": 27, "entry": 9, "wavelet": 8, "scale": 5, "hmm": 8}:
        raise ValueError(f"Incomplete candidate ledger: {stages}")
    controls = read_rows(directory, "additive_matched_clock_controls.csv")
    if {(r["stage"], r["candidate"]) for r in controls} != {
        (s, c) for s in ("wavelet", "scale", "hmm") for c in ("clock", "shared")
    } or len(controls) != 6:
        raise ValueError("The three stages require six matched-clock controls")

    def key(row):
        return row["year"], row["account"], row["interpretation"]

    months = defaultdict(list)
    for row in read_rows(directory, "monthly_comparison.csv"):
        months[key(row)].append(row)
        check_amount(float(row["gross_usd"]) - float(row["fees_usd"]) - float(row["slippage_usd"]),
                     row["net_usd"], f"{row['month']} after-cost P&L")
        check_amount(float(row["passive_2btc_pnl_usd"]) + float(row["net_usd"]),
                     row["total_pnl_usd"], f"{row['month']} holding plus overlay")
    summaries = read_rows(directory, "strategy_summary.csv")
    summary_keys = {key(row) for row in summaries}
    if len(summaries) != 10 or len(summary_keys) != len(summaries) or months.keys() != summary_keys:
        raise ValueError("The five account/policy rows must be present in both periods")
    annual_active = {}
    for row in summaries:
        year = row["year"]
        book = months[key(row)]
        end_month = {"2025": 12, "2026": 11}[year]
        expected_months = [f"{year}-{n:02}" for n in range(1, end_month + 1)]
        if sorted(r["month"] for r in book) != expected_months:
            raise ValueError(f"Missing or duplicated clearing month for {key(row)}")
        for metric in ("gross_usd", "fees_usd", "slippage_usd", "net_usd", "total_pnl_usd",
                       "direction_gross_usd", "basis_gross_usd", "entries", "fills"):
            check_amount(sum(float(r[metric]) for r in book), row[metric], f"{key(row)} {metric}")
        if float(row["spot_btc"]) != 2 or int(row["end_contracts"]) != 0:
            raise ValueError("Expected two retained spot coins and a flat period-end futures book")
        if row["interpretation"] == "best_active_diagnostic":
            annual_active[year] = float(row["net_usd"])
        else:
            check_amount(row["net_usd"], 0, f"{key(row)} passive or equal replacement")
    check_amount(annual_active["2025"], frozen["decisions"][-1]["incremental_usd"], "Selected active replay")
    if frozen["deployment"] != "passive" or annual_active["2025"] >= 0:
        raise ValueError("The registered development decision must agree with its active P&L")
    funding = {r["period"]: r for r in read_rows(directory, "funding_summary.csv")}
    for period, value in (("2025_development", annual_active["2025"]),
                          ("2026_forward", annual_active["2026"]),
                          ("continuous", sum(annual_active.values()))):
        check_amount(funding[period]["net_futures_usd"], value, f"{period} funding cash flow")
    return annual_active


if __name__ == "__main__":
    for sample, amount in verify_report().items():
        print(f"{sample} frozen active overlay, net USD {amount:,.2f}")
    print("Verified 57 candidates, 6 controls, 23 clearing months and the passive decision.")
