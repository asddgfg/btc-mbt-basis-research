"""Precompute 2025 HMM states only after the broadest cost screen establishes the tied parent.

The HMM depends on the Roll/OLS innovation and physical microstructure, not the other
26 models' innovations. A checksum against the actual production call protects the cache;
the common 27-model eligibility mask is still applied only after every fit completes.
"""

import hashlib
import json
import os
import time

import rerun as r

STATE = r.FRESH / "fresh_hmm_states"


def key(frame, signal, pd):
    """Fingerprint all model columns, temporal ordering and the OLS innovation."""
    h = hashlib.sha256()
    h.update(json.dumps(list(frame.columns)).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    h.update(pd.util.hash_pandas_object(signal, index=True).values.tobytes())
    return h.hexdigest()


def obtain(month, frame, signal, pd):
    """Return regenerated state labels if their actual training inputs match bit-for-bit."""
    stem = STATE / month
    if not stem.with_suffix(".json").is_file():
        return None
    record = json.loads(stem.with_suffix(".json").read_text(encoding="utf8"))
    if key(frame, signal, pd) != record["input_sha256"]:
        return None
    return pd.read_parquet(stem.with_suffix(".parquet")), record["hmm"]


def main():
    """Generate HMM states per chronological 2025 development fold with the original seed and settings."""
    r.start()
    f = r.inputs()
    from dynamic_forecast import calendar

    pd, np = f.pd, f.np
    while not (
        (r.BASE / "is_execution_done.json").exists()
        and (r.RUN / "upstream/anchors_ready.json").exists()
    ):
        time.sleep(5)
    assert json.loads((r.BASE / "is_execution_done.json").read_text())["best_net_edge_bp"] < 0
    eig = [
        "row_id",
        "log_futures",
        "log_etf",
        "Roll_original_etf",
        "Roll_original_futures",
        "spot_return",
        "future_return",
        "beta_prior",
        "spot_volume",
        "future_volume",
    ]
    ids = f.IDS + ["signal_segment_id", "joint_observed"]
    raw = pd.read_parquet(
        f.RAW, columns=list(dict.fromkeys([*eig, *[k for k in ids if k != "role"]]))
    )
    anchor = pd.read_parquet(r.MODEL / "anchors/1m/Roll_original.parquet", columns=["innovation"])
    assert raw.index.equals(anchor.index)
    windows = calendar(raw, list(f.MONTHS))
    STATE.mkdir(exist_ok=True, parents=True)
    for month in f.MONTHS:
        stem = STATE / month
        if stem.with_suffix(".json").exists():
            continue
        fit, cal, dep = windows[month]
        rows = raw.date.between(fit[0], dep[-1]) & raw.available_at.le(f.STOP)
        part = raw.loc[rows].copy()
        part["role"] = np.select(
            [part.date.isin(fit), part.date.isin(cal)], ["fit", "cal"], default="deploy"
        )
        base = (
            part[ids]
            .merge(part[eig], on="row_id", how="left", validate="one_to_one")
            .rename(
                columns={
                    "log_etf": "spot_close",
                    "log_futures": "future_close",
                    "Roll_original_etf": "liquidity_etf",
                    "Roll_original_futures": "liquidity_futures",
                }
            )
        )
        innovation = anchor.loc[rows, "innovation"].reset_index(drop=True)
        out, diagnostics = f.native.state_labels(base, innovation)
        out.to_parquet(stem.with_suffix(".parquet"), compression="zstd")
        pending = stem.with_suffix(".tmp")
        pending.write_text(
            json.dumps(dict(input_sha256=key(base, innovation, pd), hmm=diagnostics), default=str),
            encoding="utf8",
        )
        os.replace(pending, stem.with_suffix(".json"))
        print("Fresh HMM", month, len(out), flush=True)


if __name__ == "__main__":
    main()
