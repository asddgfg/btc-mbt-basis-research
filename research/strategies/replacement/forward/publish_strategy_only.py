"""Produce outcome tables in active USD only. Never add BTC inventory returns."""

import csv
import json
from decimal import Decimal
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs/btc_forward_2026"


def read(path):
    """Read a BOM-tolerant CSV of strategy results into records."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    """Write the forward report with the field order of the first record."""
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    """Reconcile gross P&L, fees and slippage and publish active dollars by month."""
    freeze = json.loads((OUT / "selection_from_2025.json").read_text(encoding="utf8"))
    check = json.loads((OUT / "upper/entry_check.json").read_text(encoding="utf8"))
    assert freeze["winner"] == "no unique winner"
    old = read(OUT.parent / "btc_reselect_2025/策略損益_逐月與全年.csv")[-1]
    pnl = read(OUT / "upper/monthly_strategy_pnl.csv")
    tested = read(OUT / "upper/entry_checks_by_month.csv")
    assert (
        len(tested) == len(pnl) == 11
        and sum(int(r["cme_sessions"]) for r in tested) == check["sessions"]
    )
    months = []
    for m, p in zip(tested, pnl):
        assert p["month"] == m["month"]
        g, c, s, n = (
            Decimal(p[k])
            for k in (
                "strategy_gross_usd",
                "strategy_fees_usd",
                "strategy_slippage_usd",
                "strategy_net_usd",
            )
        )
        assert abs(g - c - s - n) < Decimal(".01")
        months.append(
            {
                "月份": p["month"],
                "起始CME交易日": m["first_cme_date"],
                "最後CME交易日": m["last_cme_date"],
                "原始上側訊號分鐘": m["raw_signal_minutes"],
                "同時滿足方向與成交條件的訊號分鐘": m[
                    "signal_and_upper_executable_minutes"
                ],
                "通過成本門檻的訊號分鐘": m["selected_passing_minutes"],
                "替代開倉次數": p["strategy_entries"],
                "替代退出次數": p["strategy_exits"],
                "策略毛損益_USD": f"{g:.2f}",
                "策略手續費_USD": f"{c:.2f}",
                "策略滑點_USD": f"{s:.2f}",
                "策略費後增益_USD": f"{n:.2f}",
                "期末MBT張數": p["end_mbt_lots"],
            }
        )
    write("樣本外逐月策略損益.csv", months)
    net = sum(Decimal(v["策略費後增益_USD"]) for v in months)
    rows = [
        {
            "上漲曝險條件": "接近100%原有BTC曝險",
            "策略": "繼續持有BTC（比較基準）",
            "2025策略費後增益_USD": "0.00",
            "2026截至11月20日策略費後增益_USD": "0.00",
        },
        {
            "上漲曝險條件": "接近100%原有BTC曝險",
            "策略": "鎖定的原始Roll＋OLS多頭替代",
            "2025策略費後增益_USD": f"{Decimal(old['策略費後淨損益_USD']):.2f}",
            "2026截至11月20日策略費後增益_USD": f"{net:.2f}",
        },
    ]
    write("樣本內外策略比較.csv", rows)
    print("Validated", len(months), "OOS months; net active P&L:", net)


if __name__ == "__main__":
    main()
