"""Replay the actual replacement account with every legally executable upper signal enabled."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "btc_extension_2025"
OUT = HERE.parents[1] / "outputs/btc_reselect_2025"
sys.path.insert(0, str(OLD))
from long_account import run, pd, np
from original_adapter import market_inputs


def main():
    """Replay the BTC replacement reference and reconcile it with the passive account."""
    raw = pd.read_parquet(OLD / "signals.parquet")
    raw["upper_signal"] = (
        raw.can_enter & raw.upper_event.ge(0) & raw.date.ge("2025-03-01")
    )
    assert raw.upper_signal.sum() == 100294
    t, book = market_inputs()
    log = OUT / "account"
    result = run(t, book, raw, "replacement", "primary", log)
    bench = (
        HERE.parents[1] / "outputs/btc_extension_2025/benchmarks/primary/benchmark95"
    )
    daily = pd.read_csv(log / "daily.csv")
    passive = pd.read_csv(bench / "daily.csv")
    netcol = "nav" if "nav" in passive else "end_nav_usd"
    if netcol not in passive:
        netcol = "nav_usd"
    assert len(daily) == len(passive) == 254 and daily.date.equals(passive.date)
    np.testing.assert_allclose(daily.nav, passive[netcol], atol=1e-6, rtol=0)
    assert result["entries"] == result["end_mbt"] == 0
    f = pd.read_csv(log / "fills.csv")
    assert len(f) == 1 and f.iloc[0]["kind"] == "base"
    monthly = pd.read_csv(log / "monthly.csv")
    base_month = pd.read_csv(bench / "monthly.csv")
    assert monthly.month.equals(base_month.month)
    df = pd.DataFrame(
        dict(
            month=monthly.month,
            net_account_pnl_usd=monthly.mtm_net_usd,
            passive95_pnl_usd=base_month.mark_to_market_pnl_usd,
            incremental_pnl_usd=monthly.mtm_net_usd - base_month.mark_to_market_pnl_usd,
            substitutions=0,
            end_btc=monthly.spot_qty,
            end_mbt=monthly.mbt_lots,
        )
    )
    assert df.incremental_pnl_usd.abs().max() < 1e-6
    df.to_csv(
        OUT / "monthly.csv", index=False, encoding="utf-8-sig", float_format="%.9f"
    )
    print(
        "100294 hypothetical alarms, no qualifying replacement; all 254 NAVs match.",
        flush=True,
    )


if __name__ == "__main__":
    main()
