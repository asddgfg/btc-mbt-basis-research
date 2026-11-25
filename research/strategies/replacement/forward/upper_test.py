"""Frozen BTC replacement OOS. Scan the full upper excursion universe before applying the model."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "btc_extension_2025"))
from long_account import adverse, coverage, pd, np
from signal_inputs import centers
from upper_alarm import OUT, STOP


def compute():
    """Check all upper excursions against trading costs before counting model-selected entries."""
    cols = [
        "available_at",
        "date",
        "trade_session",
        "contract",
        "etf_close",
        "futures_close",
        "block",
        "beta_prior",
        "can_enter",
    ]
    p = pd.read_parquet(HERE / "physical.parquet", columns=cols).reset_index(drop=True)
    assert p.available_at.is_unique and p.available_at.is_monotonic_increasing
    p = p.loc[p.available_at.le(STOP)].reset_index(drop=True)
    p["upper_event"], p["upper_beta"], p["upper_center"], p["upper_room_bp"] = centers(
        p, p.beta_prior.to_numpy(), 1
    )
    base25 = pd.read_parquet(
        WORK / "btc_extension_2025/signals.parquet",
        columns=["available_at", "date", "can_enter", "upper_beta", "upper_room_bp"],
    ).set_index("available_at")
    ref = base25.loc[base25.date.ge("2025-03-01")]
    prior = p[
        p.date.between("2025-03-01", "2025-12-31")
        & p.trade_session
        & p.available_at.le(ref.index.max())
    ].set_index("available_at")
    assert prior.index.equals(ref.index)
    np.testing.assert_array_equal(prior.can_enter, ref.can_enter)
    np.testing.assert_allclose(prior.upper_beta, ref.upper_beta, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        prior.upper_room_bp, ref.upper_room_bp, rtol=0, atol=1e-7
    )
    t = p.loc[p.trade_session & p.date.ge("2026-01-01")].copy()
    assert t.available_at.max() == STOP and t.date.min() == pd.Timestamp("2026-01-02")
    alarms = pd.read_parquet(HERE / "upper_alarm.parquet").set_index("available_at")
    eligible = t.can_enter & t.upper_event.ge(0)
    t["signal"] = t.available_at.map(alarms.alarm).fillna(False).astype(bool)
    s = t.etf_close
    f = t.futures_close
    b = t.upper_beta
    future_fee = np.where(t.available_at.lt("2026-07-01"), 2.02, 2.01)
    room, cost = coverage(s, f, b, t.upper_room_bp * (1 + b) / 10000, 0.006, future_fee)
    t["projected_cost_bp"] = cost
    t["net_edge_bp"] = room - cost
    t["spot_entry_fee_only_bp"] = (
        10_000 * 0.006 * adverse(s, False, True) / ((1 + b) * s)
    )
    # Give the eventual spot repurchase the optimistic $1m+ account-volume tier.
    t["optimistic_exit_edge_bp"] = t.net_edge_bp + 10_000 * (0.006 - 0.0018) * adverse(
        s, True, True
    ) / ((1 + b) * s)
    assert (
        np.isfinite(
            t.loc[
                eligible,
                [
                    "upper_room_bp",
                    "projected_cost_bp",
                    "net_edge_bp",
                    "spot_entry_fee_only_bp",
                ],
            ]
        )
        .all()
        .all()
    )
    t.rename(columns={"etf_close": "spot", "futures_close": "future"}, inplace=True)
    t.to_parquet(HERE / "upper_execution.parquet", index=False, compression="zstd")
    month = t.date.dt.strftime("%Y-%m")
    months = []
    for stamp, seg in t.groupby(month):
        u = seg.loc[eligible.loc[seg.index]]
        selected = u[u.signal]
        months.append(
            dict(
                month=stamp,
                first_cme_date=seg.date.min().date(),
                last_cme_date=seg.date.max().date(),
                cme_sessions=seg.date.nunique(),
                cme_open_minutes=len(seg),
                all_upper_executable_minutes=len(u),
                all_upper_events=u.upper_event.nunique(),
                all_passing_minutes=int(u.net_edge_bp.ge(0).sum()),
                best_unfiltered_net_edge_bp=u.net_edge_bp.max(),
                raw_signal_minutes=int(seg.signal.sum()),
                signal_and_upper_executable_minutes=len(selected),
                signal_and_upper_events=selected.upper_event.nunique(),
                selected_passing_minutes=int(selected.net_edge_bp.ge(0).sum()),
                best_selected_net_edge_bp=selected.net_edge_bp.max(),
            )
        )
    m = pd.DataFrame(months)
    m.to_csv(OUT / "entry_checks_by_month.csv", index=False)
    u = t[eligible]
    fields = [
        "available_at",
        "contract",
        "spot",
        "future",
        "upper_event",
        "upper_beta",
        "upper_room_bp",
        "projected_cost_bp",
        "net_edge_bp",
        "signal",
    ]
    u.nlargest(25, "net_edge_bp")[fields].to_csv(
        OUT / "strongest_feasible_minutes.csv", index=False
    )
    selected = u[u.signal]
    info = dict(
        first_date=str(t.date.min().date()),
        last_date=str(t.date.max().date()),
        utc_end=str(t.available_at.max()),
        sessions=int(t.date.nunique()),
        minutes=len(t),
        executable_upper_minutes=len(u),
        excursions=int(u.upper_event.nunique()),
        economically_passing_upper_minutes=int(u.net_edge_bp.ge(0).sum()),
        signal_upper_minutes=len(selected),
        signal_upper_events=int(selected.upper_event.nunique()),
        economically_passing_signal_minutes=int(selected.net_edge_bp.ge(0).sum()),
        best_unfiltered_net_bp=float(u.net_edge_bp.max()),
        best_signal_net_bp=float(selected.net_edge_bp.max()),
        highest_upper_room_bp=float(u.upper_room_bp.max()),
        best_net_if_discounted_spot_exit_18bp=float(u.optimistic_exit_edge_bp.max()),
        best_selected_net_if_discounted_spot_exit_18bp=float(
            selected.optimistic_exit_edge_bp.max()
        ),
        best_net_if_only_sell_spot_fee_charged_bp=float(
            (u.upper_room_bp - u.spot_entry_fee_only_bp).max()
        ),
        initial_spot_taker_rate=0.006,
        mbt_fee_per_side_jan_jun=2.02,
        mbt_fee_per_side_jul_nov=2.01,
        prior_profit_permission=False,
        direction="sell owned BTC and buy MBT",
        frozen_representative="Roll_original + OLS, 95% upper tail, zero extra bp, single full affordable order",
        development_parity="Exact can_enter; 2025 Mar-Dec upper beta/room agree (tolerances 1e-9 and 1e-7 bp).",
    )
    (OUT / "entry_check.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info, flush=True)
    if selected.net_edge_bp.ge(0).any():
        print("Requires funded replay.", flush=True)
    else:
        m = pd.DataFrame(
            {
                "month": m.month,
                "strategy_entries": 0,
                "strategy_exits": 0,
                "strategy_gross_usd": 0.0,
                "strategy_fees_usd": 0.0,
                "strategy_slippage_usd": 0.0,
                "strategy_net_usd": 0.0,
                "end_mbt_lots": 0,
            }
        )
        m.to_csv(OUT / "monthly_strategy_pnl.csv", index=False)


if __name__ == "__main__":
    compute()
