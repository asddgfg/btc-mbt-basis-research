"""Causal ETH-USD / CME MET component signals using the BTC study's native estimators.

Inputs use the original Coinbase/CME physical minute schema. All timestamps in outputs are
UTC without a display timezone; available_at is the right endpoint of the observed minute.
Masks decide signal admission only. Sizing, trading sessions, trade prices, order costs,
the frozen spread centre and the permission to open a funded position belong to the account.
"""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
BTC = WORK / "btc_mbt_2025_2026"
SOURCE = (
    Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
)
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(name, "1")
sys.path[:0] = [str(Path(os.environ.get("BTC_MBT_DEPS") or (SOURCE / ".deps")).expanduser().resolve()), str(SOURCE), str(BTC), str(BTC / "dynamic_code")]
import numpy as np
import pandas as pd

FACTORS = (
    "Roll_original",
    "Roll_log",
    "CS",
    "AR",
    "OHL",
    "CHL",
    "CHLO",
    "OHLC",
    "EDGE",
)
MODELS = ("ols", "classical", "learned")
SCALES = ("rolling", "ddivf", "rolling_centered", "ddivf_centered")
IDS = ["row_id", "date", "interval_start", "available_at", "contract", "role"]
END = pd.Timestamp("2025-12-31")


@lru_cache(maxsize=1)
def natives():
    """Load the archived estimators once and verify the nine-factor catalogue."""
    import dynamic_forecast as forecast
    import engine_features as engine
    import massive_overlays as overlays

    if tuple(forecast.METHODS) != FACTORS:
        raise ValueError("Original factor catalogue changed")
    return forecast, engine, overlays


def prepare_market(market):
    """Build all 18 signed liquidity estimates and native static anchors on physical time."""
    return _prepare_market(market, "MET")


def _prepare_market(market, contract_root):
    """Build native minute features from a contiguous grid of named, in-sample contracts."""
    fc, engine, _ = natives()
    if not isinstance(market.index, pd.DatetimeIndex) or market.index.tz is None:
        raise ValueError("market index must contain timezone-aware UTC minute starts")
    idx = market.index.tz_convert("UTC")
    if not idx.equals(pd.date_range(idx.min(), idx.max(), freq="min")):
        raise ValueError(
            "Supply every physical minute including closed slots; mark closed slots in trade_session"
        )
    clearing_dates = pd.to_datetime(market.session_end_date)
    if clearing_dates.dropna().max() > END:
        raise ValueError("The development input contains a session after 2025-12-31")
    contracts = market.loc[market.trade_session, "contract"].dropna().astype(str)
    if (
        contracts.empty
        or not contracts.str.fullmatch(contract_root + r"[FGHJKMNQUVXZ]\d{1,4}").all()
    ):
        raise ValueError(
            f"Expected named CME {contract_root} contracts on open sessions"
        )
    physical = engine.physical_input(market)
    context = engine.environment()
    liquidity, audit = engine.minute_liquidity.estimators(
        context, engine.minute_liquidity.native_roll(context), physical
    )
    raw = liquidity.copy()
    raw["date"] = pd.to_datetime(physical.session_end_date)
    raw["interval_start"] = physical.interval_start
    raw["available_at"] = physical.available_at
    raw["contract"] = physical.contract
    raw["signal_segment_id"] = physical.signal_segment_id
    for leg, legacy in (("spot", "etf"), ("future", "futures")):
        closes = physical[legacy + "_close"]
        raw[leg + "_log"] = np.log(closes.where(closes.gt(0)))
        raw[leg + "_volume"] = physical[legacy + "_volume"].to_numpy(float)
    raw["log_etf"] = raw.spot_log
    # The native BTC data path reconstructs the unadjusted price before applying
    # its additive roll offset. Keep the exact transform used by the archived fits.
    adjusted = np.exp(raw.future_log) + market.signal_offset.to_numpy(float)
    raw["log_futures"] = np.log(adjusted.where(adjusted.gt(0)))
    raw["joint_observed"] = raw.spot_log.notna() & raw.future_log.notna()
    raw = raw[raw.date.notna()].reset_index(drop=True)
    raw["row_id"] = np.arange(len(raw))
    adjacent = (
        raw.contract.eq(raw.contract.shift())
        & raw.signal_segment_id.eq(raw.signal_segment_id.shift())
        & raw.interval_start.diff().eq(pd.Timedelta(minutes=1))
    )
    for leg in ("spot", "future"):
        raw[leg + "_return"] = raw[leg + "_log"].diff().where(adjacent)
    valid = raw.joint_observed.copy()
    for factor in FACTORS:
        anchor = fc.anchor(raw, factor, 1)
        valid &= np.isfinite(
            anchor[["prediction", "innovation", "beta_coefficient"]]
        ).all(axis=1)
        for col in anchor:
            raw[f"{factor}_{col}"] = anchor[col]
    raw["beta_prior"] = raw.Roll_original_beta_coefficient
    raw["grid_valid"] = valid
    raw.attrs["liquidity_audit"] = audit
    return raw


def vintages(raw, months):
    """Use 40 prior CME sessions to fit, 20 to calibrate, then evaluate a held month."""
    fc, _, _ = natives()
    return fc.calendar(raw, months)


def fit_vintage(raw, month, factor, directory, models=MODELS):
    """Write monthly native innovations and (if requested) the fitted KalmanNet weights."""
    fc, _, _ = natives()
    if factor not in FACTORS or not models or set(models) - set(MODELS):
        raise ValueError("Unknown component")
    if pd.Period(month).year != 2025:
        raise ValueError("Only 2025 development folds may be requested")
    dates = vintages(raw, [month]).get(month)
    if dates is None:
        raise ValueError(
            f"{month} lacks 40 fit sessions plus 20 strictly prior calibration sessions"
        )
    fit, cal, dep = dates
    used = raw[raw.date.between(fit[0], dep[-1])].copy()
    for field in ("prediction", "innovation", "beta_coefficient"):
        used[field] = used[f"{factor}_{field}"]
    target = Path(directory) / factor / (month + ".parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    fc.one(used, factor, 1, dates, target, need=tuple(models))
    out = pd.read_parquet(target)
    if not out.available_at.equals(used.available_at.reset_index(drop=True)):
        raise ValueError("Forecast clock changed")
    if not fit[-1] < cal[0] <= cal[-1] < dep[0]:
        raise ValueError("Leaking calibration calendar")
    return out


def native_grid(folds):
    """Intersect the observed clocks for all nine factors and three model innovations."""
    if set(folds) != set(FACTORS):
        raise ValueError("The BTC matched grid requires all nine factors")
    first = folds[FACTORS[0]].reset_index(drop=True)
    cols = ["innovation_" + model for model in MODELS]
    common = pd.Series(True, index=first.index)
    for factor in FACTORS:
        frame = folds[factor].reset_index(drop=True)
        pd.testing.assert_frame_equal(first[IDS], frame[IDS], check_dtype=False)
        common &= frame.joint_observed & np.isfinite(frame[cols]).all(axis=1)
    return first, common


def crossing(score, clock, roles, states=None, history=None, require_negative=None):
    """Flag negative deployment innovations at or below their calibration-state fifth percentile."""
    cal = roles.eq("cal") & (clock if history is None else history)
    dep = roles.eq("deploy") & clock
    groups = pd.Series(0, index=score.index) if states is None else states
    eligible = pd.Series(False, index=score.index)
    table = []
    if not cal.any():
        return eligible, table
    pooled = score[cal].quantile(0.05)
    # A state absent from calibration uses the pooled calibration tail, never deployment scores.
    for state in sorted(groups[cal | dep].dropna().unique()):
        sample = cal & groups.eq(state)
        threshold = score[sample].quantile(0.05) if sample.any() else pooled
        mask = dep & groups.eq(state)
        eligible |= mask & score.lt(0) & score.le(threshold)
        table.append(
            dict(
                state=int(state),
                fit_n=int(sample.sum()),
                threshold_log_units=float(threshold),
                used_global_fallback=not sample.any(),
            )
        )
    if require_negative is not None:
        eligible &= require_negative.lt(0)
    return eligible, table


def core_alarms(folds):
    """Return deployment signals and calibration cutoffs for all 27 factor/model pairs."""
    base, common = native_grid(folds)
    dep = base.role.eq("deploy")
    out = base.loc[dep, IDS].copy()
    out["grid_clock"] = common[dep]
    cutoffs = {}
    for factor in FACTORS:
        for model in MODELS:
            slug = factor + "_" + model
            values = folds[factor].reset_index(drop=True)["innovation_" + model]
            mask, cutoffs[slug] = crossing(values, common, base.role)
            out[slug] = mask[dep]
    return out.reset_index(drop=True), cutoffs


def state_labels(frame, hf):
    """Fit each HMM on its training rows and verify prefix-stable out-of-fit state labels."""
    _, _, original = natives()
    from experiments.hmm_validation_models import apply_model
    from experiments.liquidity_methods.hmm_adapter import fit_model
    from threadpoolctl import threadpool_limits

    models = json.loads(
        (SOURCE / "experiments/hmm_ohlcv/research_config.json").read_text(
            encoding="utf8"
        )
    )["engine"]["models"]
    cfg = json.loads((SOURCE / "config.json").read_text(encoding="utf8"))[
        "hmm_validation"
    ]
    m = original.features(frame, 1)
    m["high_frequency"] = hf
    inputs = sorted(
        {col for name in original.HMM.values() for col in models[name]["columns"]}
    )
    m["common_valid"] = (
        m.joint_observed & m.valid_hedge & np.isfinite(m[inputs]).all(axis=1)
    )
    m["hmm_clock_index"] = (
        m.common_valid.cumsum()
        + 2 * m.signal_segment_id.ne(m.signal_segment_id.shift()).cumsum()
    )
    train = m.role.eq("fit")
    apply = m[~train]
    labels = pd.DataFrame(index=m.index)
    diagnostics = {}
    for tag, key in original.HMM.items():
        spec = models[key]
        with threadpool_limits(1):
            model = fit_model(m[train], spec["columns"], spec["states"], 0.98, cfg)
            result = apply_model(apply, model)
            cut = len(apply) // 2
            early = apply_model(apply.iloc[:cut], model)
        pd.testing.assert_series_equal(
            early.state, result.state.iloc[:cut], check_names=False
        )
        labels[tag] = result.state.reindex(m.index)
        diagnostics[tag] = dict(
            states=spec["states"],
            columns=spec["columns"],
            failure=model.get("failure"),
            seed=model.get("seed"),
            prefix_checked=cut,
        )
    return labels, diagnostics


def overlay_alarms(raw, folds, factor, model, stage, wave=None, scale=None):
    """Evaluate only the requested downstream branch. Every stage retains a matched-clock control."""
    if (
        stage not in ("wavelet", "scale", "hmm")
        or factor not in FACTORS
        or model not in MODELS
    ):
        raise ValueError("Unknown stage or frozen parent")
    if stage == "wavelet" and (wave or scale) or stage == "scale" and scale:
        raise ValueError("A candidate cannot also be its own locked parent")
    _, _, native = natives()
    scored, common = native_grid(folds)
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
    base = scored[IDS + ["signal_segment_id", "joint_observed"]].merge(
        raw[fields], on="row_id", how="left", validate="one_to_one"
    )
    base = base.rename(
        columns={
            "log_futures": "future_close",
            "log_etf": "spot_close",
            factor + "_etf": "liquidity_etf",
            factor + "_futures": "liquidity_futures",
        }
    )
    innovation = folds[factor].reset_index(drop=True)["innovation_" + model]
    role = base.role
    parent = innovation
    valid = common.copy()
    diagnostics = {}
    require_negative = None
    if stage == "wavelet" or wave:
        wave_scores = native.wavelet_scores(base, innovation)
        wave_ready = valid & np.isfinite(wave_scores).all(axis=1)
        if wave:
            parent = wave_scores[wave]
            valid = wave_ready
    if stage == "scale" or scale:
        scale_scores = native.ddivf_scores(base, parent, 1).rename(
            columns={"scaled": "ddivf", "centered": "ddivf_centered"}
        )
        scale_ready = valid & np.isfinite(scale_scores[list(SCALES)]).all(axis=1)
        if scale:
            require_negative = parent
    if stage == "wavelet":
        candidates = wave_scores
        aligned = wave_ready
    elif stage == "scale":
        candidates = scale_scores[list(SCALES)]
        aligned = scale_ready
        require_negative = parent
    else:
        states, diagnostics = state_labels(base, parent)
        if scale:
            parent = scale_scores[scale]
            valid = scale_ready
        aligned = valid & states.notna().all(axis=1)
        candidates = None
    dep = role.eq("deploy")
    out = base.loc[dep, IDS].copy()
    # Compare changing the eligible minutes alone with changing the calibration clock as well.
    controls = {
        "unrestricted": (valid, valid),
        "clock": (aligned, valid),
        "shared": (aligned, aligned),
    }
    cuts = {}
    for k, (active, hist) in controls.items():
        sign = require_negative if stage == "hmm" else None
        gate, cuts[k] = crossing(
            parent, active, role, history=hist, require_negative=sign
        )
        out[k] = gate[dep]
    if stage == "hmm":
        for tag in states:
            gate, cuts[tag] = crossing(
                parent,
                aligned,
                role,
                states=states[tag],
                require_negative=require_negative,
            )
            out[tag] = gate[dep]
    else:
        for k in candidates:
            gate, cuts[k] = crossing(
                candidates[k], aligned, role, require_negative=require_negative
            )
            out[k] = gate[dep]
    return out.reset_index(drop=True), dict(
        thresholds=cuts, hmm=diagnostics, profit_permission=False
    )
