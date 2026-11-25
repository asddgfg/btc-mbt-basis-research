"""40-session matched classical Kalman and original three-GRU KalmanNet vintages."""

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
OUT = WORK / "dynamic_data"
ORIG = Path(os.environ["BTC_MBT_MODEL_ROOT"]).expanduser().resolve()
SOURCE = (
    Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
)
for k in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "dynamic_native_cache"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path[:0] = [
    str(Path(os.environ.get("BTC_MBT_DEPS") or (SOURCE / ".deps")).expanduser().resolve()),
    str(SOURCE),
    str(SOURCE / "experiments/liquidity_methods"),
    str(ORIG / "paper06_kalmannet"),
    str(ORIG / "liquidity_alarm_grid_dev/models"),
]
sys.modules.setdefault("coverage", None)
import numpy as np
import pandas as pd

METHODS = (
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


def __getattr__(name):
    """Load historical estimator exports on demand for callers of the original API."""
    if name == "ActiveLiquidityKalman":
        from robust_equilibrium import ActiveLiquidityKalman

        return ActiveLiquidityKalman
    if name == "minimize":
        from scipy.optimize import minimize

        return minimize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def save(frame, path):
    """Atomically publish a compressed Parquet frame from a process-specific temporary file."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.pending")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def save_json(obj, path):
    """Atomically publish JSON metadata, rejecting non-finite numeric values."""
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.pending")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, indent=2, default=str), encoding="utf8"
    )
    tmp.replace(path)


@contextmanager
def model_lock(target):
    """Blind OOS prefits and the chosen-model replay may request this same vintage."""
    import msvcrt

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a+b") as fh:
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        while True:
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(2)
        try:
            yield
        finally:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def raw_data(n, engine):
    """Align liquidity intervals, adjusted signal prices and observed volume on one clock."""
    chunks = []
    for path in sorted((engine / "paired").glob("*.parquet")):
        feature = (
            engine / "features" / f"{n}m" / "BTC" / path.stem / "liquidity.parquet"
        )
        liquidity = pd.read_parquet(feature).reset_index(drop=True)
        p = pd.read_parquet(
            path,
            columns=[
                "contract",
                "signal_offset",
                "trade_session",
                "spot_volume",
                "future_volume",
                "spot_carried",
                "future_carried",
            ],
        )
        t = pd.DatetimeIndex(pd.to_datetime(liquidity.interval_start, utc=True))
        idx = p.index.get_indexer(t)
        assert min(idx) >= 0 and t.is_monotonic_increasing
        liquidity["contract"] = p.contract.iloc[idx].astype(str).to_numpy()
        liquidity["date"] = pd.to_datetime(liquidity.session_end_date)
        liquidity["interval_start"] = t.tz_localize(None)
        liquidity["available_at"] = liquidity.interval_start + pd.Timedelta(minutes=n)
        liquidity["spot_log"] = liquidity.log_etf
        liquidity["future_log"] = liquidity.log_futures
        # Preserve unadjusted leg prices for returns. Only the signal uses the
        # continuous futures price obtained by adding the roll offset in dollars.
        raw_f = np.exp(liquidity.log_futures)
        offsets = p.signal_offset.iloc[idx].to_numpy()
        liquidity["log_futures"] = np.log((raw_f + offsets).where(raw_f + offsets > 0))
        for leg in ("spot", "future"):
            volume = p[leg + "_volume"].mask(p[leg + "_carried"], 0.0).to_numpy(float)
            liquidity[leg + "_volume"] = np.lib.stride_tricks.sliding_window_view(
                volume, n
            ).sum(axis=1)[idx]
        liquidity["joint_observed"] = (
            liquidity.spot_log.notna() & liquidity.future_log.notna()
        )
        liquidity = liquidity[liquidity.date.notna()].copy()
        chunks.append(liquidity)
    a = pd.concat(chunks, ignore_index=True)
    assert a.interval_start.is_monotonic_increasing and a.interval_start.is_unique
    a["row_id"] = np.arange(len(a))
    same = a.contract.eq(a.contract.shift()) & a.signal_segment_id.eq(
        a.signal_segment_id.shift()
    )
    for col, raw in (("spot_return", "spot_log"), ("future_return", "future_log")):
        a[col] = (
            a[raw]
            .diff()
            .where(same & a.interval_start.diff().eq(pd.Timedelta(minutes=n)))
        )
    return a


def anchor(raw, method, n):
    """Fit a segment's first identifiable 1,200-row anchor and predict subsequent observations."""
    from robust_equilibrium import ActiveLiquidityKalman

    x = raw[["log_futures", method + "_etf", method + "_futures"]].to_numpy(float)
    y = raw.log_etf.to_numpy(float)
    good = raw.joint_observed.to_numpy() & np.isfinite(x).all(axis=1) & np.isfinite(y)
    pred = np.full(len(raw), np.nan)
    beta = pred.copy()
    window = 1200
    for group in raw.groupby(
        raw.signal_segment_id.ne(raw.signal_segment_id.shift()).cumsum(), sort=False
    ).indices.values():
        hit = group[good[group]]
        for k in range(0, len(hit) - window, window):
            ix = hit[k : k + window]
            try:
                fit = ActiveLiquidityKalman(x[ix], y[ix], 1e-4)
            except ValueError:
                continue
            # A fit becomes available after the last observation in its window.
            # Keep earlier rows missing and hold the coefficients until the segment ends.
            ii = hit[k + window :]
            xx = x[ii][:, fit.active_mask]
            pred[ii] = ((xx - fit.means) / fit.scales) @ fit.theta[1:] + fit.theta[0]
            beta[ii] = fit.theta[1] / fit.scales[0]
            break
    return pd.DataFrame(
        dict(prediction=pred, innovation=y - pred, beta_coefficient=beta)
    )


def calendar(raw, months):
    """Split prior clearing dates into 40 fit and 20 calibration dates per deployment month."""
    days = pd.DatetimeIndex(pd.unique(raw.date)).sort_values()
    vintages = {}
    for name in months:
        month = pd.Period(name, freq="M")
        deployment = days[days.to_period("M") == month]
        if not len(deployment):
            continue
        available = days[days < deployment[0]]
        if len(available) < 60:
            vintages[name] = None
        else:
            past = available[-60:]
            vintages[name] = (past[:40], past[40:], deployment)
    return vintages


def prepare(g, method, n, fit_dates):
    """Scale inputs on fit dates and mark discontinuities for innovations and price changes."""
    import model

    cols = ["log_futures", method + "_etf", method + "_futures"]
    valid = g.joint_observed & np.isfinite(
        g[cols + ["log_etf", "innovation", "beta_coefficient"]]
    ).all(axis=1)
    f = g.loc[valid]
    fit = f.date.isin(fit_dates).to_numpy()
    if fit.sum() < 20 or not fit[0]:
        raise ValueError("Insufficient prior observations")
    # Freeze predictor scaling and innovation RMS on fit dates. Calibration
    # and deployment must use the same units, even after a large price jump.
    xi = f[cols].to_numpy(float)
    means = xi[fit].mean(axis=0)
    sd = xi[fit].std(axis=0, ddof=1)
    if sd[0] < 1e-14:
        raise ValueError("Unidentified price factor")
    flat = sd <= 1e-14
    sd[flat] = 1.0
    x = np.column_stack([np.ones(len(f)), (xi - means) / sd])
    x[:, np.flatnonzero(flat) + 1] = 0.0
    original = f.innovation.to_numpy(float)
    scale = float(np.sqrt(np.mean(original[fit] ** 2)))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Unidentified innovation scale")
    reset = (
        f.signal_segment_id.ne(f.signal_segment_id.shift())
        | f.contract.ne(f.contract.shift())
        | f.beta_coefficient.ne(f.beta_coefficient.shift())
    ).to_numpy()
    # A missing bar or new clearing date breaks the observed increment. A new
    # contract, anchor or signal segment also invalidates the filter's prior state.
    gap = (
        reset
        | f.interval_start.diff().ne(pd.Timedelta(minutes=n)).to_numpy()
        | f.date.ne(f.date.shift()).to_numpy()
    )
    dy = f.log_etf.diff().to_numpy() / scale
    dy[gap] = 0.0
    _, rho, _ = model.fit_rho(original[fit], ~gap[fit])
    return dict(
        x=x,
        y=original / scale,
        dy=dy,
        reset=reset,
        gap=gap,
        fit=fit,
        scale=scale,
        rho=rho,
        ids=f.index.to_numpy(),
    )


def gaussian(a):
    """Fit positive process and observation variances and return classical filter errors."""
    from scipy.optimize import minimize

    import classical
    import model

    z = np.ascontiguousarray(a["x"][:, 1])
    m = a["fit"]
    rho = a["rho"]
    train = (z[m], a["y"][m], a["reset"][m], a["gap"][m], rho)

    def loss(logvar):
        """Evaluate the training likelihood in unconstrained log-variance coordinates."""
        return classical.forward(*train, np.exp(logvar), False)[0]

    guesses = ([1e-4, 1e-4, 0.01, 0.05], [1e-3, 0.001, 0.001, 0.1])
    trials = [
        minimize(
            loss,
            np.log(s),
            method="L-BFGS-B",
            bounds=[tuple(np.log([1e-10, 10.0]))] * 4,
            options=dict(maxiter=150, ftol=1e-10),
        )
        for s in guesses
    ]
    fitted = [v for v in trials if v.success and np.isfinite(v.fun)]
    if not fitted:
        raise ValueError("Neither original Gaussian likelihood fit converged")
    best = min(fitted, key=lambda z: z.fun)
    var = np.exp(best.x)
    classical.check_reference(*train, var)
    _, err, prior = classical.forward(z, a["y"], a["reset"], a["gap"], rho, var, True)
    model.check(err, prior, a)
    return err, var


def one(
    g, method, n, dates, target, need=("ols", "classical", "learned"), revision=None
):
    """Fit the requested estimators for one vintage and publish its innovations and provenance."""
    import model

    fit_dates, cal_dates, dep_dates = dates
    a = prepare(g, method, n, fit_dates)
    f = g[
        [
            "row_id",
            "date",
            "available_at",
            "interval_start",
            "contract",
            "signal_segment_id",
            "joint_observed",
        ]
    ].copy()
    f["role"] = np.select(
        [f.date.isin(fit_dates), f.date.isin(cal_dates)],
        ["fit", "cal"],
        default="deploy",
    )
    f["innovation_ols"] = g.innovation
    audit = dict(
        method=method,
        frequency=n,
        fit_first=str(fit_dates.min().date()),
        fit_last=str(fit_dates.max().date()),
        calibration_first=str(cal_dates.min().date()),
        calibration_last=str(cal_dates.max().date()),
        deploy_first=str(dep_dates.min().date()),
        deploy_last=str(dep_dates.max().date()),
        training_observations=int(a["fit"].sum()),
        rho=a["rho"],
        scale=a["scale"],
    )
    if revision is not None:
        audit["raw_sha256"] = revision
        audit["bound_input_revision"] = True
    if "classical" in need:
        err, v = gaussian(a)
        f.loc[a["ids"], "innovation_classical"] = err * a["scale"]
        audit["gaussian_variances"] = v.tolist()
    if "learned" in need:
        import gain_net

        train = a["fit"]
        params = gain_net.fit(
            a["x"][train],
            a["y"][train],
            a["dy"][train],
            a["reset"][train],
            a["gap"][train],
            seed=42,
            scale=a["scale"],
            rho=a["rho"],
        )
        err, prior = gain_net.infer(
            params, a["x"], a["y"], a["dy"], a["reset"], a["gap"], a["scale"]
        )
        model.check(err, prior, a)
        f.loc[a["ids"], "innovation_learned"] = err * a["scale"]
        audit.update(
            network_seed=42,
            network_parameters=params["parameter_count"],
            epochs_mse=params["stage1_epoch_mse"],
        )
        model.HERE = target.parent / "weights"
        model.HERE.mkdir(exist_ok=True, parents=True)
        model.save_weights(params, target.stem)
    save(f, target)
    save_json(audit, target.with_suffix(".json"))


def fit_path(n, method, month):
    """Locate a monthly model, using the released market revision for OOS fits."""
    release = OUT / f"release_oos_feed_{n}m.json"
    if month >= "2026-01" and release.is_file():
        sha = json.loads(release.read_text("utf8"))["raw_sha256"]
        area = (
            "blind_final_fits"
            if os.environ.get("MBT_FINAL_BLIND_MODEL") == "1"
            else "deployed_fits"
        )
        return OUT / area / sha / f"{n}m" / method / (month + ".parquet")
    return OUT / "fits" / f"{n}m" / method / (month + ".parquet")


def supplies_models(fit, need):
    """Check whether the fit receipt contains every requested estimator's parameters."""
    return ("classical" not in need or "gaussian_variances" in fit) and (
        "learned" not in need or "network_parameters" in fit
    )


def adopt_proven_cache(target, previous, receipt, month, need, final_blind=False):
    """Reuse a fit only when its input revision, vintage and requested weights are verified."""
    metapath = previous.with_suffix(".json")
    if previous == target or not metapath.is_file() or not previous.is_file():
        return False
    eligible = json.loads(receipt.read_text("utf8"))
    old = json.loads(metapath.read_text("utf8"))
    if not supplies_models(old, need):
        return False
    same = old.get("raw_sha256") == eligible["raw_sha256"]
    equivalent = old.get("raw_sha256") == eligible.get(
        "previous_raw_sha256"
    ) and month in eligible.get("equivalent_prediction_vintages", [])
    # Reuse a prior fit only if it predates the release, except for a blind
    # run whose own metadata explicitly binds it to exactly these inputs.
    known_before = metapath.stat().st_mtime_ns < receipt.stat().st_mtime_ns
    verified_final = final_blind and same and old.get("bound_input_revision", False)
    if not ((known_before and (same or equivalent)) or verified_final):
        return False
    # Existing and live blind fits have separate paths and locks from the published tape.
    relative = Path("weights/network_fits") / (month + ".npz")
    weight = previous.parent / relative
    if "learned" in need and not weight.is_file():
        return False
    if weight.is_file():
        (target.parent / relative).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(weight, target.parent / relative)
    shutil.copyfile(previous, target)
    old.update(
        raw_sha256=eligible["raw_sha256"],
        bound_input_revision=True,
        reused_exact_input_vintage=True,
        source_cache_revision=old.get("raw_sha256"),
    )
    save_json(old, target.with_suffix(".json"))
    return True


def run(n, methods, first, last, engine, need=("ols", "classical", "learned")):
    """Fit requested monthly predictors under a per-target lock and check the input revision."""
    raw_file = OUT / "raw" / f"{n}m.parquet"
    receipt = OUT / f"final_oos_feed_{n}m.json"
    starting_revision = (
        json.loads(receipt.read_text("utf8"))["raw_sha256"]
        if last >= "2026-01"
        else None
    )
    raw = pd.read_parquet(raw_file) if raw_file.is_file() else raw_data(n, engine)
    months = [str(s) for s in pd.period_range(first, last, freq="M")]
    windows = calendar(raw, months)
    for method in methods:
        anchor_file = OUT / "anchors" / f"{n}m" / (method + ".parquet")
        a = (
            pd.read_parquet(anchor_file)
            if anchor_file.is_file()
            else anchor(raw, method, n)
        )
        g = pd.concat([raw, a], axis=1)
        for month, dates in windows.items():
            if dates is None:
                continue
            target = fit_path(n, method, month)
            revision = None
            if month >= "2026-01":
                revision = starting_revision
            with model_lock(target):
                if (
                    revision is not None
                    and json.loads(receipt.read_text("utf8"))["raw_sha256"] != revision
                ):
                    print(
                        n,
                        "predictor cache revision changed; stop stale batch",
                        flush=True,
                    )
                    return
                if target.exists() and target.with_suffix(".json").exists():
                    previous_file = target.with_suffix(".json")
                    previous = json.loads(previous_file.read_text("utf8"))
                    binding = (
                        revision is None
                        or previous.get("bound_input_revision")
                        or previous_file.stat().st_mtime_ns < receipt.stat().st_mtime_ns
                    )
                    if (
                        previous.get("raw_sha256") == revision
                        and binding
                        and supplies_models(previous, need)
                    ):
                        continue
                legacy = OUT / "fits" / f"{n}m" / method / (month + ".parquet")
                if month >= "2026-01" and adopt_proven_cache(
                    target, legacy, receipt, month, need
                ):
                    continue
                if revision is not None:
                    speculative = (
                        OUT
                        / "blind_final_fits"
                        / revision
                        / f"{n}m"
                        / method
                        / (month + ".parquet")
                    )
                    official = (
                        OUT
                        / "deployed_fits"
                        / revision
                        / f"{n}m"
                        / method
                        / (month + ".parquet")
                    )
                    official_meta = official.with_suffix(".json")
                    if (
                        target == speculative
                        and official_meta.is_file()
                        and supplies_models(
                            json.loads(official_meta.read_text("utf8")), need
                        )
                    ):
                        continue
                    if adopt_proven_cache(
                        target, speculative, receipt, month, need, final_blind=True
                    ):
                        continue
                f = g.loc[g.date.between(dates[0][0], dates[2][-1])].copy()
                one(f, method, n, dates, target, need=need, revision=revision)
            print(n, method, month, "complete", flush=True)


def freeze_inputs(n, engine):
    """Save all static anchors and their common finite-row mask for a given frequency."""
    raw = raw_data(n, engine)
    mask = raw.joint_observed.to_numpy().copy()
    for method in METHODS:
        a = anchor(raw, method, n)
        save(a, OUT / "anchors" / f"{n}m" / (method + ".parquet"))
        mask &= np.isfinite(a[["prediction", "innovation", "beta_coefficient"]]).all(
            axis=1
        )
        if method == "Roll_original":
            raw["beta_prior"] = a.beta_coefficient
    raw["grid_valid"] = mask
    save(raw, OUT / "raw" / f"{n}m.parquet")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--frequency", type=int, required=True, choices=(1, 5, 15))
    cli.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    cli.add_argument("--first", default="2025-01")
    cli.add_argument("--last", default="2025-12")
    cli.add_argument("--engine", type=Path, default=WORK / "engine")
    cli.add_argument("--freeze-inputs", action="store_true")
    opts = cli.parse_args()
    if opts.freeze_inputs:
        freeze_inputs(opts.frequency, opts.engine)
    else:
        run(opts.frequency, opts.methods, opts.first, opts.last, opts.engine)
