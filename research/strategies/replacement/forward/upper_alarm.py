"""Frozen positive Roll OLS alarm, prior twenty clearing dates, on the native all-factor grid."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "eth_component_selection"))
from signals import pd, np

DATA = WORK / "btc_mbt_2025_2026/dynamic_data"
IS = WORK / "btc_reselect_2025"
OUT = WORK.parent / "outputs/btc_forward_2026/upper"
STOP = pd.Timestamp("2026-11-20 21:00")


def monthly_upper_alarm(raw, period, dates):
    """Return deployable upper alarms and the preceding fit and calibration windows.

    Dates are CME clearing dates. The cutoff is estimated on eligible history.
    Each deployment flag uses only its own completed minute and that fixed cutoff.
    """
    deployment = raw.date.dt.to_period("M").eq(period)
    deployed_dates = raw.date.loc[deployment]
    prior_dates = dates[dates < deployed_dates.min()]
    fit_dates = prior_dates[-60:-20]
    calibration_dates = prior_dates[-20:]
    assert len(fit_dates) == 40 and len(calibration_dates) == 20
    assert (
        fit_dates.max() < calibration_dates.min()
        and calibration_dates.max() < deployed_dates.min()
    )
    history = raw.date.isin(calibration_dates) & raw.grid_valid & raw.joint_observed
    cutoff = raw.loc[history, "innovation"].quantile(0.95)
    columns = ["available_at", "date", "contract", "innovation", "grid_valid"]
    frame = raw.loc[deployment, columns].copy()
    # A negative cutoff cannot make a negative innovation an upper-tail signal.
    frame["alarm"] = (
        frame.grid_valid & frame.innovation.gt(0) & frame.innovation.ge(cutoff)
    )
    return frame, cutoff, fit_dates, calibration_dates, int(history.sum())


def main():
    """Calibrate monthly upper tails, reproduce 2025 alarms and save frozen 2026 signals."""
    rawfile = DATA / "raw/1m.parquet"
    expected = json.loads((DATA / "final_oos_feed_1m.json").read_text("utf-8-sig"))
    with rawfile.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest() == expected["raw_sha256"]
        )
    raw = pd.read_parquet(
        rawfile,
        columns=[
            "row_id",
            "date",
            "available_at",
            "contract",
            "grid_valid",
            "joint_observed",
        ],
    )
    anchor = pd.read_parquet(
        DATA / "anchors/1m/Roll_original.parquet", columns=["innovation"]
    )
    assert raw.index.equals(anchor.index) and np.array_equal(
        raw.row_id, np.arange(len(raw))
    )
    raw["innovation"] = anchor.innovation
    raw = raw.loc[raw.available_at.le(STOP)].copy()
    assert raw.available_at.is_unique and raw.available_at.is_monotonic_increasing
    original = pd.read_parquet(
        IS / "core_upper.parquet",
        columns=["available_at", "grid_clock", "Roll_original_ols"],
    ).set_index("available_at")
    cut2025 = (
        pd.read_csv(IS / "core_upper_thresholds.csv")
        .query("candidate=='Roll_original_ols'")
        .set_index("month")
    )
    dates = pd.DatetimeIndex(raw.date.unique()).sort_values()
    windows = []
    signals = []
    for period in pd.period_range("2025-03", "2026-11", freq="M"):
        f, threshold, fit, cal, calibration_count = monthly_upper_alarm(
            raw, period, dates
        )
        rep = f.date
        name = str(period)
        if period.year == 2025:
            valid = f.set_index("available_at").loc[
                original.index.intersection(f.available_at)
            ]
            if valid.empty:
                raise ValueError("Missing 2025 reference")
            np.testing.assert_array_equal(
                valid.grid_valid, original.loc[valid.index, "grid_clock"]
            )
            np.testing.assert_array_equal(
                valid.alarm, original.loc[valid.index, "Roll_original_ols"]
            )
            assert abs(float(cut2025.loc[name, "cutoff"]) - threshold) < 1e-10
        else:
            signals.append(f)
        windows.append(
            dict(
                month=name,
                first_fit=str(fit.min().date()),
                last_fit=str(fit.max().date()),
                first_cal=str(cal.min().date()),
                last_cal=str(cal.max().date()),
                first_dep=str(rep.min().date()),
                last_dep=str(rep.max().date()),
                n_cal=calibration_count,
                cutoff=threshold,
                alarms=int(f.alarm.sum()),
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(windows).to_csv(OUT / "upper_alarm_vintages.csv", index=False)
    pd.concat(signals, ignore_index=True).to_parquet(
        HERE / "upper_alarm.parquet", index=False, compression="zstd"
    )
    print(
        "2025 parity checked, OOS alarm counts:",
        [(x["month"], x["alarms"]) for x in windows if x["month"] >= "2026-01"],
        flush=True,
    )


if __name__ == "__main__":
    main()
