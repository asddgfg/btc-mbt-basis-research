"""Stage registered market inputs and archived comparison data separately from fresh results."""

import os
from pathlib import Path
import shutil

BTC = "work/btc_mbt_2025_2026"
ROLL = f"{BTC}/improved_pdf_retest/stage2/roll_until_return"
SIGNAL = f"{ROLL}/signal_price_open"
SCORES = "outputs/btc_mbt_2025_2026/improved_stage2_2025/rolling_entry_outcomes/signal_price_open"

# Exact input families consumed by the supported run. In particular there is no
# matching pattern in work/full_rerun_20261125, the native writers' destination.
INPUTS = (
    *(
        f"{BTC}/combined/{name}"
        for name in (
            "bars/*.csv.gz",
            "contracts.json",
            "coverage.json",
            "schedules.json",
            "early_sessions/*.json",
        )
    ),
    f"{BTC}/coinbase/BTC-USD_*.parquet",
    "outputs/combo_research/history/source/contracts/BA*.json",
    "outputs/combo_research/asof_btc/contracts/BA*.json",
    f"{BTC}/engine_r216/paired/*.parquet",
    f"{BTC}/dynamic_data/raw/1m.parquet",
    f"{BTC}/dynamic_data/anchors/1m/*.parquet",
    f"{BTC}/dynamic_data/fits/1m/*/2025-*.parquet",
    f"{BTC}/dynamic_data/fits/1m/*/weights/network_fits/2025-*.npz",
    f"{ROLL}/old_center.parquet",
    f"{BTC}/improved_pdf_retest/stage2/estimator/anchor/signals.parquet",
    "work/btc_forward_2026/physical.parquet",
    "work/btc_forward_2026/roll_ols.parquet",
    f"{SIGNAL}/grid27/by_month.csv",
    *(
        f"{SIGNAL}/{case}/masks_thresholds.csv"
        for case in ("components27", "sym4_scale4", "sym4_scale_hmm")
    ),
    f"{SCORES}/grid27/ranking.csv",
    *(
        f"{SCORES}/{case}/results.csv"
        for case in (
            "staged9",
            "hurdle9",
            "joint18",
            "downstream_components",
            "sym4_scale4",
            "sym4_scale_hmm_rolling_only",
        )
    ),
    *(
        f"outputs/btc_extension_2025/pure/{fee}/{name}"
        for fee in ("primary", "legacy")
        for name in ("fills.csv", "monthly.csv", "trades.csv", "summary.json")
    ),
    "outputs/btc_cv_metrics/stat_lower_gate_by_month.csv",
    "outputs/btc_reselect_2025/account/daily.csv",
    "outputs/btc_reselect_2025/candidate_results.csv",
    "outputs/btc_reselect_2025/monthly.csv",
    "outputs/btc_forward_2026/upper/monthly_strategy_pnl.csv",
    "outputs/btc_forward_2026/upper/entry_checks_by_month.csv",
    "outputs/btc_forward_2026/selection_from_2025.json",
)


def input_inventory(workspace: Path, raw_inputs: dict[Path, Path] | None = None) -> list[Path]:
    """Resolve each required family before creating the first destination file."""
    files = set()
    for pattern in INPUTS:
        if raw_inputs is not None and pattern.startswith((f"{BTC}/combined/", f"{BTC}/coinbase/")):
            selected = [p for p in raw_inputs if p.match(pattern)]
            if not selected:
                raise FileNotFoundError(f"Verified bundle lacks required raw family: {pattern}")
            files.update(selected)
            continue
        matches = [p for p in workspace.glob(pattern) if p.is_file()]
        if not matches:
            raise FileNotFoundError(f"Required research input is missing: {workspace / pattern}")
        files.update(p.relative_to(workspace) for p in matches)
    return sorted(files)


def stage_inputs(
    workspace: Path, runtime: Path, paths: list[Path], raw_inputs: dict[Path, Path] | None = None
) -> None:
    """Mount input-only files by hard link on the same volume, or copy across volumes."""
    for relative in paths:
        source = (raw_inputs or {}).get(relative, workspace / relative)
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"An input would overwrite staged source: {relative}")
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
