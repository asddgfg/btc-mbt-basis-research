"""Reconcile incremental USD P&L against the original clearing-month ledgers."""

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from btc_mbt.utils.artifacts import atomic_text, read_json, write_json

DEVELOPMENT = tuple(f"2025-{n:02d}" for n in range(1, 13))
FORWARD = tuple(f"2026-{n:02d}" for n in range(1, 12))
MONTHS = DEVELOPMENT + FORWARD


def monthly_rows(path: Path, expected: tuple[str, ...]) -> dict:
    """Require one row for every registered month, including months with zero trades."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["month"]: row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(expected):
        raise ValueError(f"Missing, unexpected or duplicate clearing months in {path}")
    return indexed


def amount(row: dict, key: str) -> Decimal:
    """Reject missing and nonfinite values before computing a USD difference."""
    value = Decimal(row[key])
    if not value.is_finite():
        raise ValueError(f"Nonfinite {key} for {row['month']}")
    return value


@dataclass(frozen=True)
class ReferenceLedgers:
    """The original IS accounts and OOS controls under the registered fee schedule."""

    arbitrage: dict
    first_entry_gate: dict
    replacement: dict
    active_forward: dict

    @classmethod
    def load(cls, outputs: Path):
        """Verify the original tie decision before using passive BTC as the comparator."""
        policy = read_json(outputs / "btc_forward_2026/selection_from_2025.json")
        if policy["best_is_incremental_usd"] != 0 or policy["winner"] != "no unique winner":
            raise ValueError("The archived passive tie-break does not apply")
        return cls(
            monthly_rows(outputs / "btc_extension_2025/pure/primary/monthly.csv", DEVELOPMENT),
            monthly_rows(outputs / "btc_cv_metrics/stat_lower_gate_by_month.csv", FORWARD),
            monthly_rows(outputs / "btc_reselect_2025/monthly.csv", DEVELOPMENT),
            monthly_rows(outputs / "btc_forward_2026/upper/monthly_strategy_pnl.csv", FORWARD),
        )

    def reference_month(self, month: str) -> tuple[Decimal, Decimal, str]:
        """Use the OOS zero-trade proof only when even the best first entry fails."""
        if month in DEVELOPMENT:
            return (
                amount(self.arbitrage[month], "mtm_net_usd"),
                amount(self.replacement[month], "incremental_pnl_usd"),
                "2025 正式費率套利月帳",
            )
        gate = self.first_entry_gate[month]
        if int(gate["eligible_before_innovation"]) != 0 or amount(gate, "best_net_bp") >= 1:
            raise ValueError(f"The archived no-first-trade proof fails in {month}")
        return (
            Decimal(0),
            amount(self.active_forward[month], "strategy_net_usd"),
            "舊版全分鐘成本上限，無法開首筆倉",
        )


def strategy_columns(name: str, old: Decimal, new: Decimal, entries: int) -> dict:
    """Preserve ledger precision for both the Excel exporter and CSV consumers."""
    return {
        f"{name}_old_usd": str(old),
        f"{name}_new_usd": str(new),
        f"{name}_delta_usd": str(new - old),
        f"{name}_entries": entries,
    }


def compare_months(run: Path, references: ReferenceLedgers) -> list:
    """Compare the two frozen strategies and their predeclared active control."""
    arb = monthly_rows(run / "arb/monthly_normalized.csv", MONTHS)
    lng = monthly_rows(run / "long/monthly_normalized.csv", MONTHS)
    rows = []
    for month in MONTHS:
        previous, active, provenance = references.reference_month(month)
        rows.append(
            {
                "month": month,
                "sample": "開發期" if month in DEVELOPMENT else "樣本外",
                **strategy_columns(
                    "arb", previous, amount(arb[month], "net_usd"), int(arb[month]["entries"])
                ),
                **strategy_columns(
                    "long", Decimal(0), amount(lng[month], "net_usd"), int(lng[month]["entries"])
                ),
                **strategy_columns(
                    "active",
                    active,
                    amount(lng[month], "active_net_usd"),
                    int(lng[month]["active_entries"]),
                ),
                "old_arb_evidence": provenance,
            }
        )
    return rows


def period_summary(rows: list, sample: str, name: str) -> dict:
    """Count economically meaningful differences using the registered half-cent cutoff."""
    selected = [row for row in rows if row["sample"] == sample]
    diffs = [amount(row, f"{name}_delta_usd") for row in selected]
    return dict(
        sample=sample,
        strategy=name,
        months=len(selected),
        old_net_usd=str(sum(amount(r, f"{name}_old_usd") for r in selected)),
        new_net_usd=str(sum(amount(r, f"{name}_new_usd") for r in selected)),
        entries=sum(r[f"{name}_entries"] for r in selected),
        max_abs_delta_usd=str(max(map(abs, diffs))),
        differing_at_cent=[
            r["month"] for r, d in zip(selected, diffs) if abs(d) >= Decimal(".005")
        ],
    )


def reduced_fee_control(run: Path, outputs: Path) -> dict:
    """Reconcile only the 12 months for which the reduced-fee study was registered."""
    old = monthly_rows(outputs / "btc_extension_2025/pure/legacy/monthly.csv", DEVELOPMENT)
    new = monthly_rows(run / "arb/legacy_monthly_normalized.csv", DEVELOPMENT)
    return {
        m: strategy_columns(
            "legacy",
            amount(old[m], "mtm_net_usd"),
            amount(new[m], "net_usd"),
            int(new[m]["entries"]),
        )
        for m in DEVELOPMENT
    }


def reconcile(
    run: Path, outputs: Path, destination: Path, *, json_destination: Path | None = None
) -> dict:
    """Build both reports from validated inputs; a failed validation publishes neither file."""
    rows = compare_months(run, ReferenceLedgers.load(outputs))
    summary = [
        period_summary(rows, sample, name)
        for sample in ("開發期", "樣本外")
        for name in ("arb", "long", "active")
    ]
    report = dict(monthly=rows, summary=summary, legacy=reduced_fee_control(run, outputs))
    write_json(json_destination or destination / "comparison.json", report)
    with atomic_text(destination / "monthly_comparison.csv", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return report
