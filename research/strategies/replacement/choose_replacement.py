"""Screen each calibrated recipe against the common replacement execution book and rank in USD."""

import json
from features import HERE, FACTORS, MODELS, IDS, pd, np
from economic_bound import coverage

OUT = HERE.parents[1] / "outputs/btc_reselect_2025"
PARENT = "Roll_original_ols"


def main():
    """Check the historical cost bound and export the 2025 replacement selection."""
    t = pd.read_parquet(HERE.parent / "btc_extension_2025/signals.parquet").set_index(
        "available_at"
    )
    valid = (t.date.ge("2025-03-01") & t.can_enter & t.upper_event.ge(0)).to_numpy()
    assert valid.sum() == 100294
    b = t.upper_beta
    _, cost = coverage(
        t.spot, t.future, b, t.upper_room_bp * (1 + b) / 10000, 0.006, 2.02
    )
    edge = (t.upper_room_bp - cost).to_numpy()
    assert np.isfinite(edge[valid]).all() and edge[valid].max() < 0
    ledger = json.loads((OUT / "account/summary.json").read_text(encoding="utf8"))
    assert ledger["entries"] == 0
    rows = []
    controls = []

    def evaluate(stage, key, frame, column, hurdle=0, control=False):
        """Join one alarm to executable excursions and count minutes above its cost hurdle."""
        raw = frame[column].to_numpy(dtype=bool)
        locations = t.index.get_indexer(frame.available_at[raw])
        idx = locations[locations >= 0]
        in_event = idx[valid[idx]]
        allowed = in_event[edge[in_event] >= hurdle]
        assert not len(allowed)
        best = in_event[np.argmax(edge[in_event])] if len(in_event) else None
        row = dict(
            stage=stage,
            candidate=key,
            upper_raw_signal_minutes=int(raw.sum()),
            executable_upper_excursion_signal_minutes=len(in_event),
            upper_excursions_before_cost=int(t.upper_event.iloc[in_event].nunique()),
            best_net_edge_bp=edge[best] if best is not None else None,
            best_net_edge_time_utc=str(t.index[best]) if best is not None else None,
            required_extra_bp=hurdle,
            signal_minutes_after_cost=len(allowed),
            substitution_entries=0,
            closed_substitutions=0,
            open_substitutions_end=0,
            incremental_pnl_vs_95btc_usd=0.0,
            account_pnl_usd=ledger["mtm_net_usd"],
            account_net_annual_pct=ledger["mtm_annual_pct"],
            historical_profit_permission=False,
        )
        (controls if control else rows).append(row)

    core = pd.read_parquet(HERE / "core_upper.parquet")
    for f in FACTORS:
        for m in MODELS:
            case = f + "_" + m
            evaluate("liquidity_estimator", case, core, case)
    for h in (0, 1, 2):
        for method in ("full", "spread10", "twap10"):
            evaluate("entry", f"{h}bp_{method}", core, PARENT, h)
    for stage in ("wavelet", "scale", "hmm"):
        frame = pd.read_parquet(
            HERE / f"{stage}_upper_Roll_original_ols_none_none.parquet"
        )
        assert frame.available_at.equals(core.available_at)
        np.testing.assert_array_equal(frame.unrestricted, core[PARENT])
        for field in frame:
            if field in IDS or field == "grid_clock":
                continue
            evaluate(stage, field, frame, field, control=field in ("clock", "shared"))
    scores = pd.DataFrame(rows)
    assert scores.groupby("stage").size().to_dict() == {
        "liquidity_estimator": 27,
        "entry": 9,
        "wavelet": 8,
        "scale": 5,
        "hmm": 8,
    }
    scores.to_csv(OUT / "candidate_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(controls).to_csv(
        OUT / "matched_clock_controls.csv", index=False, encoding="utf-8-sig"
    )

    def entry(stage, arm_ids, parent):
        """Describe the representative retained for the next stage of a tied selection."""
        return dict(
            stage=stage,
            compared=len(arm_ids),
            representative_for_next_step=parent,
            all_tied=True,
            same_incremental_usd=0,
            all_candidates=arm_ids,
        )

    stages = [
        entry("liquidity_with_OLS", list(FACTORS), "Roll_original"),
        entry("estimator_with_Roll_original", list(MODELS), "ols"),
        entry("entry", list(scores[scores.stage == "entry"].candidate), "0bp_full"),
    ]
    for k in ("wavelet", "scale", "hmm"):
        stages.append(
            entry(k, list(scores[scores.stage == k].candidate), "unrestricted")
        )
    final = dict(
        application="native 95% BTC replacement: sell held BTC, buy MBT, restore BTC at center",
        period="CME 2025-01-02 through 2025-12-31, alarms March–December",
        starting_capital_usd=ledger["capital"],
        selection_criterion="USD end-of-year account P&L minus passive 95% BTC account P&L, with actual simulated commissions and slippage",
        empirical_winner=None,
        portfolio_result="keep passive 95% BTC, no active replacement",
        tie_policy="Use declared native reference factor and OLS, former basic full/0bp entry, and no optional filter for tie traversal only.",
        common_execution_rule="prior frozen BTC reference at upper excursion, nonnegative recovery after both legs actual projected trading costs",
        historical_profit_permission=False,
        stages=stages,
        raw_factor_model_cross_check=27,
        account_replay="Every executable upper excursion minute enabled; no first trade was possible even at the lowest tested margin.",
        end_nav_usd=ledger["end_nav"],
        account_net_usd=ledger["mtm_net_usd"],
        account_annual_pct=ledger["mtm_annual_pct"],
        incremental_vs_passive_usd=0.0,
    )
    (OUT / "selection.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(
        "Verified all",
        len(rows),
        "candidate rows, 6 technical clock controls, and 6 sequential decisions.",
    )


if __name__ == "__main__":
    main()
