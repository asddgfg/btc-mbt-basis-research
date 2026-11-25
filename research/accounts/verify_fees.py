"""Check causal 2025 tariffs, IBKR example, and the earlier audited BTC-tape reconstruction."""

import json
from pathlib import Path
from hashlib import sha256
from inspect import getfile

from fees import Fees, SOURCES, SPOT_BPS, SPOT_THRESHOLDS, pd

HERE = Path(__file__).resolve().parent


def verify():
    """Check spot tiers, dated MBT charges and archived fills, then write the source-hash receipt."""
    primary, legacy = Fees("primary"), Fees("legacy")
    t = pd.Timestamp("2025-01-02 00:00", tz="UTC")
    for total, new_bp in zip(SPOT_THRESHOLDS, SPOT_BPS[1:]):
        account = Fees()
        assert account.spot_fee(t, total, record=True) == total * 0.006
        assert account.spot_rate(t) == 0.006
        assert account.spot_rate(t + pd.Timedelta(nanoseconds=1)) == new_bp / 10000.0
        assert account.prior_spot_usd(t + pd.Timedelta(days=30)) == total
        assert account.prior_spot_usd(t + pd.Timedelta(days=30, nanoseconds=1)) == 0
    assert primary.mbt_fee(t) == 1.87 and primary.mbt_fee("2025-02-03") == 2.02
    assert primary.mbt_fee("2025-12-31") == 2.02
    assert legacy.mbt_fee(t) == 0.5 and legacy.spot_rate(t) == 0.001
    primary.record_spot(t, 9000)
    primary.record_spot(t, 2000)
    assert primary.prior_spot_usd(t) == 0
    assert primary.prior_spot_usd(t + pd.Timedelta(seconds=1)) == 11000
    assert primary.spot_rate(t + pd.Timedelta(seconds=1)) == 0.004
    old = HERE.parent / "eth_fee_recheck/audited_btc_spot_fills.csv"
    rows = pd.read_csv(old, parse_dates=["time"])
    fresh = Fees()
    for r in rows.itertuples(index=False):
        prior = fresh.prior_spot_usd(r.time)
        assert abs(prior - r.prev_30d_usd) < 1.0e-6
        fresh.record_spot(r.time, r.spot_usd)
    assert len(rows) == 37
    receipt = {
        "primary": "2025 registered Coinbase Exchange taker, US CME nonmember IBKR fixed example",
        "coinbase_taker_thresholds_usd": [0, *SPOT_THRESHOLDS],
        "coinbase_taker_bps": list(SPOT_BPS),
        "coinbase_tier_clock": "unsigned USD executed spot notionals, dates in [t minus 30 days, t), each strategy starts empty; exclude futures and model NAV",
        "fees_mbt_usd_side": {
            "jan_exchange": 1.00,
            "feb_dec_exchange": 1.15,
            "nfa": 0.02,
            "ibkr_fixed": 0.85,
            "total_jan": 1.87,
            "total_feb_dec": 2.02,
        },
        "legacy": {"coinbase_taker_bps": 10, "mbt_usd_side": 0.50},
        "sources": SOURCES,
        "checks": {
            "nine_spot_tiers": True,
            "interval_endpoints_and_simultaneous_fills": True,
            "jan_feb_dec_boundary": True,
            "legacy": True,
            "previous_BTC_fill_history_count": len(rows),
        },
        # The legacy module now re-exports the canonical fee book.
        "code_sha256": sha256(Path(getfile(Fees)).read_bytes()).hexdigest(),
        "prior_fill_csv_sha256": sha256(old.read_bytes()).hexdigest(),
    }
    (HERE / "fee_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(
        "Causal 30-day thresholds, boundaries, duplicate timestamps, dated broker and legacy fees passed; reconciled 37 old fills."
    )


if __name__ == "__main__":
    verify()
