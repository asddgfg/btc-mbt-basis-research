"""Replay HMM upper-tail challengers on the native BTC replacement reference."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

from features import MONTHS, overlays, pd

HERE = Path(__file__).resolve().parent
TAG = "hmm_upper_Roll_original_ols_none_none"
FOLD = HERE / "hmm_months"
ARMS = ("A", "B", "C", "V3", "VE3", "VEA3", "VEA2")


def run(month):
    """Build and validate one month's upper-tail alarms for all HMM candidates."""
    data, cuts = overlays(month, "upper", "hmm", "Roll_original", "ols")
    assert data.available_at.is_monotonic_increasing and data.available_at.is_unique
    assert {r["candidate"] for r in cuts}.issuperset(ARMS)
    # A live state may correctly have no positive upper-tail crossings.
    assert all(
        data[a].notna().all() and pd.api.types.is_bool_dtype(data[a]) for a in ARMS
    )
    data.to_parquet(FOLD / (month + ".parquet"), index=False, compression="zstd")
    pd.DataFrame(cuts).to_csv(FOLD / (month + ".csv"), index=False)
    print(month, "HMM upper masks verified", flush=True)
    return month


def main():
    """Generate any missing HMM months and concatenate them in deployment order."""
    FOLD.mkdir(exist_ok=True)
    pending = [m for m in MONTHS if not (FOLD / (m + ".csv")).exists()]
    with ProcessPoolExecutor(max_workers=3) as p:
        list(p.map(run, pending))
    data = pd.concat(
        [pd.read_parquet(FOLD / (m + ".parquet")) for m in MONTHS], ignore_index=True
    )
    cuts = pd.concat(
        [pd.read_csv(FOLD / (m + ".csv")) for m in MONTHS], ignore_index=True
    )
    assert data.available_at.is_unique and data.available_at.is_monotonic_increasing
    assert cuts.month.nunique() == 10 and cuts["quantile"].eq(0.95).all()
    data.to_parquet(HERE / (TAG + ".parquet"), index=False, compression="zstd")
    cuts.to_csv(HERE / (TAG + "_thresholds.csv"), index=False)
    print({a: int(data[a].sum()) for a in ARMS})


if __name__ == "__main__":
    main()
