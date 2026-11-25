"""Audit each funded registered comparison and separate historical preferences from financial ranking."""

from pathlib import Path
import json
import numpy as np
import pandas as pd


def threshold_audit(here, signal, months):
    """Compare each recalibrated factor, transform and HMM state cutoff in its original units."""
    old = []
    common = pd.read_csv(signal / "grid27/by_month.csv", float_precision="round_trip")
    for _, v in common[common.month.isin(months)].iterrows():
        old.append(
            (
                v.month,
                "core__" + v.factor + "__" + v.estimator,
                0,
                v.calibration_minutes,
                v.threshold_bp / 10000,
            )
        )
    configurations = [
        (
            "components27/masks_thresholds.csv",
            "wave__",
            {"unrestricted": "unrestricted", "w_raw": "shared"},
            "w_",
            "lower5",
            "cal_rows",
        ),
        (
            "sym4_scale4/masks_thresholds.csv",
            "scale__",
            {"sym4_unrestricted": "sym4", "s_raw": "shared"},
            "s_",
            "q05",
            "cal_rows",
        ),
        ("sym4_scale_hmm/masks_thresholds.csv", "hmm__", {}, "rolling_", "q05", "fit_observations"),
    ]
    for path, prefix, mapping, strip, value, n in configurations:
        table = pd.read_csv(signal / path, float_precision="round_trip")
        for _, v in table[table.month.isin(months)].iterrows():
            variant = mapping.get(v.case, v.case[len(strip) :] if v.case.startswith(strip) else "")
            if not variant or variant == "clock":
                continue
            old.append((v.month, prefix + variant, int(v.get("state", 0)), v[n], v[value]))
    old = pd.DataFrame(old, columns=["month", "case", "state", "old_n", "old_q"])
    fresh = pd.concat(
        [
            pd.read_csv(here / "is_alarms" / (m + ".csv"), float_precision="round_trip")
            for m in months
        ]
    )
    result = fresh.merge(
        old, on=["month", "case", "state"], how="left", validate="one_to_one", indicator=True
    )
    assert result["_merge"].eq("both").all()
    result["n_delta"] = result.fit_n - result.old_n
    result["q_delta"] = result.threshold_log_units - result.old_q
    result.to_csv(here / "threshold_differences.csv", index=False)
    return result


def compare_archived(here, ranked, source):
    """Join published low-fee comparisons to the same configuration after its fresh replay."""
    historical = (
        source
        / "outputs/btc_mbt_2025_2026/improved_stage2_2025/rolling_entry_outcomes/signal_price_open"
    )
    r = ranked.set_index(["case", "policy", "hurdle_bp", "capital", "clock"])
    rows = []

    def record(name, key, prior, old_net, old_minutes):
        """Match one historical scorecard row to the same costs, decision clock and sizing."""
        key = key + ("original" if name in ("original 27", "staged9") else "executable",)
        if key not in r.index:
            return
        now = r.loc[key]
        rows.append(
            dict(
                group=name,
                case=key[0],
                policy=key[1],
                hurdle_bp=key[2],
                capital=key[3],
                old_net_usd=prior[old_net],
                current_net_usd=now.closed_net_usd,
                net_difference_usd=now.closed_net_usd - prior[old_net],
                old_entries=prior.entries,
                new_entries=now.entries,
                old_alarms=prior[old_minutes],
                new_alarms=now.candidate_minutes,
            )
        )

    for _, old in pd.read_csv(historical / "grid27/ranking.csv").iterrows():
        record(
            "original 27",
            ("core__" + old.factor + "__" + old.estimator, "full", 0, 100000),
            old,
            "closed_net_usd",
            "candidate_minutes",
        )
    for group in ["staged9", "hurdle9", "joint18"]:
        for _, old in pd.read_csv(historical / group / "results.csv").iterrows():
            record(
                group,
                ("core__" + old.arm, old.policy, int(old.get("hurdle_bp", 0)), 1000000),
                old,
                "realized_net_usd",
                "raw_eligible_minutes",
            )
    for group, prefix, mapping, strip in [
        (
            "downstream_components",
            "wave__",
            {"unrestricted": "unrestricted", "w_raw": "shared"},
            "w_",
        ),
        ("sym4_scale4", "scale__", {"sym4_unrestricted": "sym4", "s_raw": "shared"}, "s_"),
        ("sym4_scale_hmm_rolling_only", "hmm__", {}, "rolling_"),
    ]:
        for _, old in pd.read_csv(historical / group / "results.csv").iterrows():
            case = mapping.get(
                old.case, old.case[len(strip) :] if old.case.startswith(strip) else ""
            )
            record(
                group,
                (prefix + case, "spread10", 1, 1000000),
                old,
                "realized_net_usd",
                "raw_eligible_minutes",
            )
    table = pd.DataFrame(rows)
    table.to_csv(here / "archived_scorecard_differences.csv", index=False)
    return table


def register(here, ranked, t, official=True):
    """Rank primary results and break actual ties using only the previously registered ordering."""
    order = json.loads((here / "tie_break_2025.json").read_text())[
        "registered_priority_when_primary_pnl_ties"
    ]
    bound = t[t.can_enter & t.event_id.ge(0)]
    gate = bound.groupby(bound.date.dt.strftime("%Y-%m")).primary_edge_bp.agg(["size", "max"])
    gate.to_csv(here / "all_minute_empty_account_bounds_2025.csv")
    if gate["max"].max() >= 0 or ranked.primary_admitted_minutes.max() != 0:
        raise ValueError(
            "All-minute first-fill impossibility no longer holds; funded primary selection is required."
        )
    # All active configurations below share the same no-fill proof. Ranking cents preserves
    # economically indistinguishable archival low-fee floating-point differences.
    selected = {}
    rows = []

    def choose(stage, values, keys):
        """Rank the funded candidates and resolve tied returns using the registered ordering."""
        frame = values.copy()
        frame["choice"] = keys.loc[frame.index]
        frame["stage"] = stage
        frame["primary_realized_usd"] = 0.0
        frame["primary_rank"] = 1
        if not official:
            frame["legacy_rank"] = (
                frame.closed_net_usd.round(2).rank(ascending=False, method="min").astype(int)
            )
            frame["legacy_gap_to_first_usd"] = frame.closed_net_usd.max() - frame.closed_net_usd
        tie = list(frame.choice[frame.primary_rank.eq(1)])
        chosen = next((k for k in order[stage] if k in tie), None)
        if chosen is None:
            raise ValueError(f"Frozen tie registration unavailable for {stage}")
        frame["selected"] = frame.choice.eq(chosen)
        rows.append(frame)
        selected[stage] = chosen

    core = ranked[ranked.capital.eq(100000)]
    choose("factor_model", core, core.case)
    parent = ranked[
        ranked.case.eq(selected["factor_model"])
        & ranked.capital.eq(1000000)
        & ranked.clock.eq("executable")
    ]
    statuses = parent[parent.policy.eq("full")]
    choose("entry_hurdle_bp", statuses, statuses.hurdle_bp)
    sizing = parent[parent.hurdle_bp.eq(selected["entry_hurdle_bp"])]
    choose("entry_policy", sizing, sizing.policy)
    for stage in ["wave", "scale", "hmm"]:
        sub = ranked[ranked.case.str.startswith(stage + "__")]
        choose(stage, sub, sub.case)
    filename = "primary_selection_by_stage.csv" if official else "selection_by_stage.csv"
    pd.concat(rows).to_csv(here / filename, index=False)
    return selected, gate
