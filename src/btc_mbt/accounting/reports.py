"""Write marked account values, realized trade attribution and dated execution journals."""

import json

import numpy as np
import pandas as pd

from .ledger import CAPITAL


def monthly_results(daily, closed):
    """Combine month-end marked changes with realized P&L attributed to the exit month."""
    months = (
        daily.assign(month=daily.date.str[:7])
        .groupby("month")
        .agg(
            nav=("nav", "last"),
            spot_qty=("spot_qty", "last"),
            mbt_lots=("mbt_lots", "last"),
        )
        .reset_index()
    )
    months["mtm_net_usd"] = months.nav.diff().fillna(months.nav.iloc[0] - CAPITAL)
    months["closed_active_usd"] = months.month.map(
        closed.groupby(pd.to_datetime(closed.exit_at).dt.strftime("%Y-%m")).active_net_usd.sum()
        if len(closed)
        else {}
    ).fillna(0.0)
    return months


def write_journals(account, alarms, dest):
    """Write order and trade records with parseable column headers even for a flat book."""
    tx = pd.DataFrame(account.cycles)
    ff = pd.DataFrame(
        account.fills,
        columns=[
            "time",
            "market_index",
            "event_id",
            "side",
            "leg",
            "symbol",
            "quantity",
            "reference",
            "fill_price",
            "phase",
            "kind",
            "fee_usd",
            "slippage_usd",
            "explicit_slippage_usd",
        ],
    )
    if account.mode != "pure" and (ff.empty or ff.iloc[0]["kind"] != "base"):
        raise ValueError("The funded BTC account must start with the recorded base purchase")
    ff.to_csv(dest / "fills.csv", index=False)
    pd.DataFrame(
        account.variation,
        columns=["time", "side", "event_id", "symbol", "variation_usd"],
    ).to_csv(dest / "variation.csv", index=False)
    pd.DataFrame(
        account.rolls,
        columns=[
            "time",
            "event_id",
            "side",
            "old",
            "new",
            "qty",
            "old_ref",
            "new_ref",
            "center_before",
            "center_after",
            "reason",
        ],
    ).to_csv(dest / "rolls.csv", index=False)
    if tx.empty:
        tx = pd.DataFrame(
            columns=[
                "side",
                "event_id",
                "entry_at",
                "exit_at",
                "closed",
                "entry_nav",
                "exit_nav",
                "active_net_usd",
                "fees_usd",
                "slippage_usd",
                "adds",
                "rolls",
            ]
        )
    tx.to_csv(dest / "trades.csv", index=False)
    pd.DataFrame(
        alarms,
        columns=[
            "time",
            "side",
            "event_id",
            "market_index",
            "contract",
            "room_bp",
            "estimated_cost_bp",
            "net_edge_bp",
            "coinbase_rate",
            "status",
        ],
    ).to_csv(dest / "signals.csv", index=False)
    return tx


def account_statistics(account, daily, tx, closed, equity):
    """Calculate money, exposure and risk metrics from this replay's actual marked period."""
    peak = np.maximum.accumulate(np.r_[CAPITAL, equity])[1:]
    calendar_days = max(
        1, (pd.Timestamp(daily.date.iloc[-1]) - pd.Timestamp(daily.date.iloc[0])).days
    )
    return dict(
        mode=account.mode,
        scenario=account.fees.scenario,
        capital=CAPITAL,
        first_session=daily.date.iloc[0],
        last_session=daily.date.iloc[-1],
        sessions=len(daily),
        entries=len(tx),
        closed=len(closed),
        open_end=len(tx) - len(closed),
        upper=int(tx.side.eq("upper").sum()),
        lower=int(tx.side.eq("lower").sum()),
        adds=int(tx.adds.sum()),
        rolls=len(account.rolls),
        total_fee_usd=account.fees_paid,
        total_slippage_usd=account.slip_paid,
        gross_including_base_usd=float(
            equity[-1] - CAPITAL + account.fees_paid + account.slip_paid
        ),
        end_nav=float(equity[-1]),
        mtm_net_usd=float(equity[-1] - CAPITAL),
        mtm_annual_pct=float(100 * ((equity[-1] / CAPITAL) ** (365 / calendar_days) - 1)),
        closed_incremental_vs_entry_base_usd=float(closed.active_net_usd.sum())
        if len(closed)
        else 0.0,
        end_spot_qty=account.spot,
        end_mbt=account.q,
        end_contract=account.symbol,
        sharpe_rf0=(
            float(daily["return"].mean() / daily["return"].std(ddof=1) * np.sqrt(252))
            if daily["return"].std(ddof=1) > 0
            else None
        ),
        max_mtm_drawdown_pct=float(100 * np.max(1 - equity / peak)),
    )


def write_account_reports(account, days, alarms, equity, dest, expected_sessions):
    """Reconcile the clearing calendar before publishing the daily, monthly and cycle ledgers."""
    daily = pd.DataFrame(days)
    if len(daily) != expected_sessions:
        raise ValueError(f"Expected {expected_sessions} clearing sessions, observed {len(daily)}")
    daily["return"] = daily.nav.div(daily.nav.shift(fill_value=CAPITAL)) - 1
    tx = write_journals(account, alarms, dest)
    closed = tx[tx.closed.eq(True)]
    months = monthly_results(daily, closed)
    daily.to_csv(dest / "daily.csv", index=False)
    months.to_csv(dest / "monthly.csv", index=False)
    stats = account_statistics(account, daily, tx, closed, equity)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    return stats
