"""Compare sealed replacement results to published outputs after both samples have run."""

import json

import rerun as r


def main():
    """Compare candidate alarm counts, executable opportunities and monthly net strategy P&L."""
    r.start()
    f = r.inputs()
    pd, np = f.pd, f.np
    if not (r.BASE / "monthly_normalized.csv").exists():
        raise ValueError("Both fresh periods must finish before examining previous results")
    previous = r.ROOT / "outputs/btc_reselect_2025"
    old_forward = r.ROOT / "outputs/btc_forward_2026/upper"
    new_scores = pd.read_csv(r.IS_OUT / "candidate_results.csv")
    old_scores = pd.read_csv(previous / "candidate_results.csv")
    names = ["stage", "candidate"]
    sorted_new = new_scores.set_index(names).sort_index()
    sorted_old = old_scores.set_index(names).sort_index()
    if not sorted_new.index.equals(sorted_old.index):
        raise ValueError("The original and fresh candidate catalogues differ")
    deltas = pd.DataFrame(index=sorted_new.index)
    for col in [
        "upper_raw_signal_minutes",
        "executable_upper_excursion_signal_minutes",
        "upper_excursions_before_cost",
        "best_net_edge_bp",
        "signal_minutes_after_cost",
        "substitution_entries",
        "incremental_pnl_vs_95btc_usd",
    ]:
        deltas[col] = sorted_new[col] - sorted_old[col]
    deltas.to_csv(r.BASE / "candidate_differences.csv")
    monthly = pd.read_csv(r.BASE / "monthly_normalized.csv").set_index("month")
    is_month = pd.read_csv(previous / "monthly.csv").set_index("month")
    oos_month = pd.read_csv(old_forward / "monthly_strategy_pnl.csv").set_index("month")
    old = pd.concat([is_month.incremental_pnl_usd, oos_month.strategy_net_usd])
    if not monthly.index.equals(old.index):
        raise ValueError("An original or regenerated clearing month is missing")
    compare = monthly.copy()
    compare["old_net_usd"] = old
    compare["old_entries"] = pd.concat([is_month.substitutions, oos_month.strategy_entries])
    compare["difference_usd"] = compare.net_usd - compare.old_net_usd
    compare["active_difference_usd"] = compare.active_net_usd - compare.old_net_usd
    compare["entry_difference"] = compare.entries - compare.old_entries
    compare["active_entry_difference"] = compare.active_entries - compare.old_entries
    compare.to_csv(r.BASE / "monthly_differences.csv")
    # Identical incremental P&L could conceal two offsetting changes on the base.
    # Compare historical and fresh financed accounts independently before subtracting.
    old_daily = pd.read_csv(previous / "account/daily.csv").set_index("date")
    new_daily = pd.read_csv(r.IS_OUT / "account/daily.csv").set_index("date")
    pd.testing.assert_index_equal(old_daily.index, new_daily.index)
    daily_fields = [
        "nav",
        "cash",
        "spot_qty",
        "mbt_lots",
        "cumulative_fee_usd",
        "cumulative_slippage_usd",
    ]
    account_delta = (new_daily[daily_fields] - old_daily[daily_fields]).abs().max()
    oos = pd.read_csv(r.OOS_OUT / "upper/entry_checks_by_month.csv").set_index("month")
    old_oos = pd.read_csv(old_forward / "entry_checks_by_month.csv").set_index("month")
    if not oos.index.equals(old_oos.index):
        raise ValueError("The OOS entry-check calendars disagree")
    fields = [
        "raw_signal_minutes",
        "signal_and_upper_executable_minutes",
        "all_passing_minutes",
        "selected_passing_minutes",
        "best_selected_net_edge_bp",
    ]
    oos_diff = oos[fields] - old_oos[fields]
    oos_diff.to_csv(r.BASE / "forward_differences.csv")
    summary = dict(
        candidate_count=len(sorted_new),
        matched_months=len(monthly),
        max_abs_candidate_count_or_usd_change=deltas.drop(columns="best_net_edge_bp")
        .abs()
        .max()
        .to_dict(),
        max_abs_candidate_edge_change_bp=float(deltas.best_net_edge_bp.abs().max()),
        max_abs_out_of_sample_change=oos_diff.abs().max().to_dict(),
        max_abs_monthly_net_usd=float(compare.difference_usd.abs().max()),
        max_abs_active_monthly_net_usd=float(compare.active_difference_usd.abs().max()),
        max_abs_entry_count_change=int(compare.entry_difference.abs().max()),
        max_abs_active_entry_count_change=int(compare.active_entry_difference.abs().max()),
        max_abs_daily_account_change=account_delta.to_dict(),
        frozen_selection_sha256=r.sha(r.OOS_OUT / "selection_from_2025.json"),
    )
    (r.BASE / "completed.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
