"""Prior-only upper alarms for the native 2025 BTC spot-replacement account.

The economic permission gate and the funded book remain outside this module.
No downward-tail archived trade candidates enter the training or calibration.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "eth_component_selection"))
import signals as native
from signals import FACTORS, MODELS, IDS, SCALES, np, pd

BTC = WORK / "btc_mbt_2025_2026"
FITS = BTC / "dynamic_data/fits/1m"
RAW = BTC / "dynamic_data/raw/1m.parquet"
MARKET = WORK / "btc_extension_2025/signals.parquet"
STOP = pd.Timestamp("2025-12-31 21:00")
MONTHS = tuple(f"2025-{i:02d}" for i in range(3, 13))
FIELDS = (
    IDS + ["joint_observed", "signal_segment_id"] + [f"innovation_{m}" for m in MODELS]
)


def vintage(month, include_fit):
    """Load factor folds for one month and verify the fit/calibration/deployment dates."""
    folds = {}
    filters = [("available_at", "<=", STOP)]
    if not include_fit:
        filters.append(("role", "in", ["cal", "deploy"]))
    for factor in FACTORS:
        p = FITS / factor / (month + ".parquet")
        proof = json.loads(p.with_suffix(".json").read_text(encoding="utf-8-sig"))
        assert proof["method"] == factor and proof["frequency"] == 1
        assert (
            proof["fit_last"]
            < proof["calibration_first"]
            <= proof["calibration_last"]
            < proof["deploy_first"]
        )
        frame = pd.read_parquet(p, columns=FIELDS, filters=filters).reset_index(
            drop=True
        )
        assert frame.loc[frame.role.eq("cal"), "date"].nunique() == 20
        if include_fit:
            assert frame.loc[frame.role.eq("fit"), "date"].nunique() == 40
        assert (
            frame.loc[frame.role.eq("deploy"), "date"]
            .dt.strftime("%Y-%m")
            .eq(month)
            .all()
        )
        folds[factor] = frame
    return folds


def alarm(
    values, eligible, roles, side, groups=None, calibration=None, sign_check=None
):
    """Calibrate signed tail alarms by state and return deployment flags and cutoffs."""
    history = roles.eq("cal") & (eligible if calibration is None else calibration)
    deployment = roles.eq("deploy") & eligible
    group = pd.Series(0, index=values.index) if groups is None else groups
    alpha = 0.95 if side == "upper" else 0.05
    pooled = values[history].quantile(alpha)
    out = pd.Series(False, index=values.index)
    details = []
    for cluster in sorted(group[history | deployment].dropna().unique()):
        cal = history & group.eq(cluster)
        # A state may first appear during deployment. Use the prior pooled
        # cutoff in that case so its first live values never set their own hurdle.
        cutoff = values[cal].quantile(alpha) if cal.any() else pooled
        crossed = (
            (values.gt(0) & values.ge(cutoff))
            if side == "upper"
            else (values.lt(0) & values.le(cutoff))
        )
        if sign_check is not None:
            crossed &= sign_check.gt(0) if side == "upper" else sign_check.lt(0)
        out |= deployment & group.eq(cluster) & crossed
        details.append(
            dict(
                state=int(cluster),
                calibration_rows=int(cal.sum()),
                pooled_fallback=not cal.any(),
                quantile=alpha,
                cutoff=float(cutoff),
            )
        )
    return out, details


def core(month, side):
    """Evaluate each factor and estimator on the same eligible minutes for a month."""
    folds = vintage(month, False)
    frame, common = native.native_grid(folds)
    deployment = frame.role.eq("deploy")
    out = frame.loc[deployment, IDS].copy()
    out["grid_clock"] = common[deployment]
    thresholds = []
    for factor in FACTORS:
        for model in MODELS:
            name = f"{factor}_{model}"
            active, rows = alarm(
                folds[factor]["innovation_" + model], common, frame.role, side
            )
            out[name] = active[deployment]
            thresholds.extend(dict(month=month, candidate=name, **r) for r in rows)
    return out, thresholds


def overlays(month, side, stage, factor, model, wave=None, scale=None):
    """Compute optional children from the chosen parent, side applied after the transform."""
    folds = vintage(month, True)
    frame, common = native.native_grid(folds)
    role = frame.role
    dep = role.eq("deploy")
    _, _, transforms = native.natives()
    fields = [
        "row_id",
        "log_futures",
        "log_etf",
        factor + "_etf",
        factor + "_futures",
        "spot_return",
        "future_return",
        "beta_prior",
        "spot_volume",
        "future_volume",
    ]
    raw = pd.read_parquet(
        RAW,
        columns=fields,
        filters=[
            ("row_id", ">=", int(frame.row_id.min())),
            ("row_id", "<=", int(frame.row_id.max())),
        ],
    )
    base = frame[IDS + ["signal_segment_id", "joint_observed"]].merge(
        raw, on="row_id", how="left", validate="one_to_one"
    )
    base = base.rename(
        columns={
            "log_etf": "spot_close",
            "log_futures": "future_close",
            factor + "_etf": "liquidity_etf",
            factor + "_futures": "liquidity_futures",
        }
    )
    parent = folds[factor]["innovation_" + model]
    valid = common.copy()
    sanity = None
    if stage == "wavelet" or wave:
        waves = transforms.wavelet_scores(base, parent)
        wave_ready = common & np.isfinite(waves).all(axis=1)
        if wave:
            parent = waves[wave]
            valid = wave_ready
    original_parent = parent
    if stage == "scale" or scale:
        scales = transforms.ddivf_scores(base, parent, 1).rename(
            columns={"scaled": "ddivf", "centered": "ddivf_centered"}
        )[list(SCALES)]
        scale_ready = valid & np.isfinite(scales).all(axis=1)
    states = None
    if stage == "wavelet":
        variants = waves
        aligned = wave_ready
    elif stage == "scale":
        variants = scales
        aligned = scale_ready
    elif stage == "hmm":
        states, _ = native.state_labels(base, original_parent)
        if scale:
            sanity = parent
            parent = scales[scale]
            valid = scale_ready
        variants = states
        aligned = valid & states.notna().all(axis=1)
    else:
        raise ValueError(stage)
    out = frame.loc[dep, IDS].copy()
    thresholds = []

    def record(name, score, clock, hist=None, groups=None, sign=None):
        """Append a candidate's deployment flags and its per-state thresholds to this panel."""
        active, rows = alarm(score, clock, role, side, groups, hist, sign)
        out[name] = active[dep]
        thresholds.extend(dict(month=month, candidate=name, **r) for r in rows)

    # The clock-only control keeps the parent's calibration window. The shared
    # control also matches calibration eligibility to the child's warm-up clock.
    record("unrestricted", parent, valid, sign=sanity)
    record("clock", parent, aligned, hist=valid, sign=sanity)
    record("shared", parent, aligned, sign=sanity)
    for candidate in variants:
        if stage == "hmm":
            record(candidate, parent, aligned, groups=states[candidate], sign=sanity)
        else:
            record(
                candidate,
                variants[candidate],
                aligned,
                sign=parent if stage == "scale" else None,
            )
    return out, thresholds


def main():
    """Build the requested monthly signal panels and write their calibration records."""
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["core", "wavelet", "scale", "hmm"])
    ap.add_argument("--factor", choices=FACTORS)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--wave")
    ap.add_argument("--scale")
    ap.add_argument("--side", choices=["upper", "lower"], default="upper")
    ap.add_argument("--month", choices=MONTHS, action="append")
    args = ap.parse_args()
    if args.stage != "core" and (not args.factor or not args.model):
        ap.error("A downstream stage requires a frozen factor and model.")
    if args.stage == "core":
        stem = f"core_{args.side}"
    else:
        stem = "_".join(
            [
                args.stage,
                args.side,
                args.factor,
                args.model,
                args.wave or "none",
                args.scale or "none",
            ]
        )
    frames = []
    thresholds = []
    for month in args.month or MONTHS:
        data, cuts = (
            core(month, args.side)
            if args.stage == "core"
            else overlays(
                month,
                args.side,
                args.stage,
                args.factor,
                args.model,
                args.wave,
                args.scale,
            )
        )
        frames.append(data)
        thresholds.extend(cuts)
    data = pd.concat(frames, ignore_index=True)
    assert data.available_at.is_monotonic_increasing and data.available_at.is_unique
    if args.month:
        stem += "_" + "_".join(args.month)
    output = HERE / (stem + ".parquet")
    tmp = output.with_suffix(".pending")
    data.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(output)
    pd.DataFrame(thresholds).to_csv(HERE / (stem + "_thresholds.csv"), index=False)
    print(stem, len(data), flush=True)


if __name__ == "__main__":
    main()
