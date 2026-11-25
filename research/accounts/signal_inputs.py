"""Reflect the native price excursion and re-calibrate the upper alarm on the same monthly vintages."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "btc_mbt_2025_2026"
ROT = BASE / "improved_pdf_retest/stage2/roll_until_return"
SOURCE = (
    Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
)
sys.path[:0] = [str(Path(os.environ.get("BTC_MBT_DEPS") or (SOURCE / ".deps")).expanduser().resolve())]
import pandas as pd
import numpy as np


def centers(frame, beta, direction):
    """The pre-crossing 32-observation log means and beta stay fixed throughout an excursion."""
    n = len(frame)
    event = np.full(n, -1, np.int64)
    hedge = np.full(n, np.nan)
    center = hedge.copy()
    deviation = hedge.copy()
    next_id = 0
    for ix in frame.loc[frame.block.ge(0)].groupby("block", sort=False).groups.values():
        ix = ix.to_numpy(dtype=int)
        s = np.log(frame.etf_close.to_numpy()[ix])
        f = np.log(frame.futures_close.to_numpy()[ix])
        # Shift by one observed bar: the crossing price must not influence its own anchor.
        sm = pd.Series(s).rolling(32).mean().shift().to_numpy()
        fm = pd.Series(f).rolling(32).mean().shift().to_numpy()
        pos = -1
        for j in range(32, len(ix)):
            if pos < 0:
                b = beta[ix[j]]
                if not np.isfinite(b) or b <= 0:
                    continue
                prev = (s[j - 1] - sm[j]) - b * (f[j - 1] - fm[j])
                now = (s[j] - sm[j]) - b * (f[j] - fm[j])
                if direction * prev > 1.0e-13 or direction * now <= 1.0e-13:
                    continue
                pos = j
                eid = next_id
                next_id += 1
            else:
                now = (s[j] - sm[pos]) - b * (f[j] - fm[pos])
                if direction * now <= 1.0e-13:
                    pos = -1
                    continue
            i = ix[j]
            event[i] = eid
            center[i] = sm[pos] - b * fm[pos]
            hedge[i] = b
            deviation[i] = 10000.0 * direction * now / (1 + b)
    return event, hedge, center, deviation


def main():
    """Construct and check the mirrored upper alarm and archived lower alarm by calibration vintage."""
    scale = ROT / "signal_price_open/sym4_scale4"
    archived = pd.read_parquet(ROT / "old_center.parquet")
    original = pd.read_parquet(
        ROT.parent / "estimator/anchor/signals.parquet",
        columns=["available_at", "beta_prior"],
    )
    assert original.available_at.equals(archived.available_at)
    t = archived.copy().reset_index(drop=True)
    for direction, side in ((-1, "lower"), (1, "upper")):
        event, beta, center, room = centers(
            t, original.beta_prior.to_numpy(), direction
        )
        if direction == -1:
            np.testing.assert_array_equal(t.event_id, event)
            np.testing.assert_allclose(
                t.estimated_room_bp, room, rtol=1e-12, atol=1e-11
            )
            np.testing.assert_allclose(t.frozen_center_log, center, rtol=0, atol=1e-14)
            np.testing.assert_allclose(t.fixed_hedge, beta, rtol=0, atol=0)
        t[side + "_event"] = event
        t[side + "_beta"] = beta
        t[side + "_center"] = center
        t[side + "_room_bp"] = room
    t = t.loc[t.trade_session].copy().reset_index(drop=True)
    chain = BASE / "improved_pdf_retest/stage1/IS/input/combined/contracts.json"
    meta = pd.DataFrame(
        json.loads(chain.read_text("utf-8-sig"))["contracts"]
    ).set_index("contract")
    cut = pd.to_datetime(meta.last_trade_date.astype(str) + " 16:00").dt.tz_localize(
        "Europe/London"
    ).dt.tz_convert("UTC").dt.tz_localize(None) - pd.Timedelta(minutes=10)
    t["can_enter"] = (
        t.close_observed & t.decision_open & t.available_at.lt(t.contract.map(cut))
    )
    thresholds = []
    clock = pd.DatetimeIndex(t.available_at)
    assert clock.is_unique
    scales = ["rolling", "ddivf", "rolling_centered", "ddivf_centered"]
    for side in ("lower", "upper"):
        t[side + "_signal"] = False
    for p in sorted((scale / "scores").glob("2025-??.parquet")):
        f = pd.read_parquet(p)
        valid = (
            f.wave_ready
            & f.grid_valid
            & f.scale_ready
            & np.isfinite(f[scales]).all(axis=1)
            & f.sym4_1.notna()
        )
        cal = f.role.eq("cal")
        dep = f.role.eq("deploy")
        assert (
            f.loc[cal, "date"].nunique() == 20
            and f.loc[cal, "date"].max() < f.loc[dep, "date"].min()
        )
        low, high = f.loc[valid & cal, "rolling"].quantile([0.05, 0.95])
        for side, mask in (
            ("lower", f.sym4_1.lt(0) & f["rolling"].lt(0) & f["rolling"].le(low)),
            ("upper", f.sym4_1.gt(0) & f["rolling"].gt(0) & f["rolling"].ge(high)),
        ):
            keys = f.loc[dep & valid & mask, "available_at"]
            idx = clock.get_indexer(keys)
            idx = idx[idx >= 0]
            t.loc[idx, side + "_signal"] = t.loc[idx, "can_enter"] & t.loc[
                idx, side + "_event"
            ].ge(0)
        thresholds.append(
            dict(
                month=p.stem,
                calibration_sessions=20,
                observations=int((valid & cal).sum()),
                lower_cutoff=low,
                upper_cutoff=high,
            )
        )
    assert not (t.lower_signal & t.upper_signal).any()
    benchmark = pd.read_parquet(scale / "candidates/s_rolling.parquet").sort_values(
        "available_at"
    )
    old = t[t.lower_signal & (t.lower_room_bp - t.estimated_cost_bp).ge(1)]
    np.testing.assert_array_equal(
        benchmark.available_at.to_numpy(), old.available_at.to_numpy()
    )
    np.testing.assert_array_equal(
        benchmark.event_id.to_numpy(), old.lower_event.to_numpy()
    )
    assert len(old) == 221 and old.lower_event.nunique() == 11
    out = t.rename(columns={"etf_close": "spot", "futures_close": "future"})
    fields = [
        "interval_start",
        "available_at",
        "date",
        "contract",
        "decision_open",
        "can_enter",
        "spot",
        "future",
    ]
    fields += [
        k
        for side in ("lower", "upper")
        for k in [
            side + "_" + j for j in ("signal", "event", "beta", "center", "room_bp")
        ]
    ]
    tmp = HERE / "signals.tmp"
    out[fields].to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(HERE / "signals.parquet")
    pd.DataFrame(thresholds).to_csv(HERE / "thresholds.csv", index=False)
    print(
        len(out), out.lower_signal.sum(), out.upper_signal.sum(), len(old), flush=True
    )


if __name__ == "__main__":
    main()
