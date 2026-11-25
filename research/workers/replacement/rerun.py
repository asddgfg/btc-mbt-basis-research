"""Rebuild the registered BTC replacement experiment with separately generated data.

Use the original, updated signal/account/selector implementations. The only paths
under the old study consulted for data are the named, raw contract trade records.
The previous output tables are deliberately accessed only by the parent's reconciliation.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace, FunctionType


BASE = Path(__file__).resolve().parent
RUN = BASE.parent
ROOT = RUN.parents[1]
STUDY = ROOT / "work/btc_mbt_2025_2026"
CODE = ROOT / "work/btc_reselect_2025"
FORWARD = ROOT / "work/btc_forward_2026"
EXT = ROOT / "work/btc_extension_2025"
FRESH = BASE / "work/btc_reselect_2025"
EXT_DIR = BASE / "work/btc_extension_2025"
FORWARD_DIR = BASE / "work/btc_forward_2026"
IS_OUT = BASE / "outputs/btc_reselect_2025"
OOS_OUT = BASE / "outputs/btc_forward_2026"
MODEL = RUN / "upstream/dynamic_data"
MARKET = RUN / "market"


def start():
    """Keep per-month numerical routines single-threaded and redirect every writable path."""
    for key in (
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(BASE / "numba_cache"))
    for directory in (FRESH, EXT_DIR, FORWARD_DIR, IS_OUT, OOS_OUT):
        directory.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [
        str(CODE),
        str(FORWARD),
        str(EXT),
        str(STUDY),
        str(STUDY / "dynamic_code"),
        str(ROOT / "work/eth_component_selection"),
    ]


def sha(path):
    """Hash an input or policy receipt without reading the old study's result tables."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    """Map production modules onto this run's regenerated folds, clocks and output dirs."""
    import features as f

    f.FITS, f.RAW, f.HERE, f.MARKET = (
        MODEL / "fits/1m",
        MODEL / "raw/1m.parquet",
        FRESH,
        EXT_DIR / "signals.parquet",
    )
    return f


def execution():
    """Rebuild the upper excursions and prove the first-order financial bound on 2025 alone."""
    from features import np, pd
    from long_account import coverage, run
    from signal_inputs import centers
    from fees import Fees

    p = pd.read_parquet(
        MARKET / "physical.parquet", filters=[("date", "<=", pd.Timestamp("2025-12-31"))]
    )
    p = p[p.available_at.le("2025-12-31 21:00")].reset_index(drop=True)
    # Build centers before removing closed minutes, exactly as the funding experiment did.
    for sign, side in ((1, "upper"), (-1, "lower")):
        for col, value in zip(
            ("event", "beta", "center", "room_bp"), centers(p, p.beta_prior.to_numpy(), sign)
        ):
            p[side + "_" + col] = value
        p[side + "_signal"] = False
    sessions = p[p.trade_session].reset_index(drop=True).copy()
    assert sessions.date.dt.year.eq(2025).all() and sessions.date.nunique() == 254
    sessions["spot"], sessions["future"] = sessions.etf_close, sessions.futures_close
    sessions["upper_signal"] = (
        sessions.date.ge("2025-03-01") & sessions.can_enter & sessions.upper_event.ge(0)
    )
    sessions.to_parquet(EXT_DIR / "signals.parquet", index=False, compression="zstd")
    eligible = sessions[sessions.upper_signal].copy()
    rate = Fees("primary").spot_rate(eligible.available_at.min())
    _, cost = coverage(
        eligible.spot,
        eligible.future,
        eligible.upper_beta,
        eligible.upper_room_bp * (1 + eligible.upper_beta) / 10000,
        rate,
        2.02,
    )
    eligible["projected_cost_bp"] = cost
    eligible["net_edge_bp"] = eligible.upper_room_bp - cost
    best = eligible.loc[eligible.groupby(eligible.date.dt.to_period("M")).net_edge_bp.idxmax()]
    best[
        [
            "available_at",
            "contract",
            "spot",
            "future",
            "upper_beta",
            "upper_event",
            "upper_room_bp",
            "projected_cost_bp",
            "net_edge_bp",
        ]
    ].to_csv(IS_OUT / "best_possible_entry_by_month.csv", index=False)
    if eligible.net_edge_bp.max() >= 0:
        raise ValueError(
            "A newly profitable upper minute requires all funded sizing variants; no all-flat inference is valid."
        )
    # An exact common-cost impossibility proof makes the original all-alarms account
    # an upper-bound replay for all 57 recipes. Run it and the actual passive book.
    # The source's market_inputs() adapter supplies individual-contract quotes/settlement;
    # substitute the regenerated clock dependency without touching any old computed signals.
    from engine_quotes import Quotes
    from original_adapter import market_inputs

    mock_parent = BASE / "account_clock"
    clock = mock_parent / "estimator/anchor/signals.parquet"
    clock.parent.mkdir(parents=True, exist_ok=True)
    clock_cols = ["interval_start", "available_at", "date", "contract"]
    p[clock_cols].to_parquet(clock, index=False, compression="zstd")
    fake_s1 = SimpleNamespace(
        OUT=mock_parent, Quotes=lambda *_: Quotes(MARKET / "engine_r216", STUDY / "combined")
    )
    fn = market_inputs.__wrapped__
    scoped = FunctionType(
        fn.__code__,
        {**fn.__globals__, "s1": fake_s1, "HERE": mock_parent / "roll_until_return"},
        fn.__name__,
        fn.__defaults__,
    )
    t, book = scoped()
    account = run(t, book, sessions, "replacement", "primary", IS_OUT / "account")
    passive = run(t, book, sessions, "benchmark95", "primary", IS_OUT / "passive")
    fills = pd.read_csv(IS_OUT / "account/fills.csv")
    assert len(fills) == 1 and fills.iloc[0]["kind"] == "base"
    fees = Fees("primary")
    fees.record_spot(fills.iloc[0].time, abs(fills.iloc[0].quantity * fills.iloc[0].fill_price))
    assert eligible.available_at.map(fees.spot_rate).eq(rate).all()
    assert (
        account["entries"] == passive["entries"] == 0
        and account["end_mbt"] == passive["end_mbt"] == 0
    )
    a = pd.read_csv(IS_OUT / "account/monthly.csv")
    b = pd.read_csv(IS_OUT / "passive/monthly.csv")
    pd.testing.assert_frame_equal(a, b)
    daily = pd.read_csv(IS_OUT / "account/daily.csv")
    pd.testing.assert_frame_equal(daily, pd.read_csv(IS_OUT / "passive/daily.csv"))
    new = pd.DataFrame(
        dict(
            month=a.month,
            net_account_pnl_usd=a.mtm_net_usd,
            passive95_pnl_usd=b.mtm_net_usd,
            incremental_pnl_usd=a.mtm_net_usd - b.mtm_net_usd,
            substitutions=0,
            end_btc=a.spot_qty,
            end_mbt=a.mbt_lots,
        )
    )
    new.to_csv(IS_OUT / "monthly.csv", index=False)
    receipt = dict(
        account_rows=len(sessions),
        examined_eligible_minutes=len(eligible),
        best_net_edge_bp=float(eligible.net_edge_bp.max()),
        eligible_events=int(eligible.upper_event.nunique()),
        minimum_cost_gate_bp=0,
        account_fills=len(fills),
        active_entries=account["entries"],
        passive_terminal_cash=float(daily.cash.iloc[-1]),
        physical_source=str(MARKET / "physical.parquet"),
    )
    (BASE / "is_execution_done.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print("Fresh 2025 broadest first-entry screen and funded account", receipt, flush=True)


def feature_month(stage, month):
    """Evaluate the production 9×3 grid or a registered downstream candidate family for one 2025 fold."""
    f = inputs()
    if stage == "hmm":
        from warm_states import obtain

        native_states = f.native.state_labels

        def verified_states(frame, signal):
            """Reuse freshly computed states only when the full production frame and signal agree."""
            stored = obtain(month, frame, signal, f.pd)
            if stored is None:
                return native_states(frame, signal)
            print("verified fresh state fit", month, flush=True)
            return stored

        f.native.state_labels = verified_states
    if stage == "core":
        data, cuts = f.core(month, "upper")
    else:
        data, cuts = f.overlays(month, "upper", stage, "Roll_original", "ols")
    fold = FRESH / stage
    fold.mkdir(exist_ok=True)
    data.to_parquet(fold / (month + ".parquet"), index=False, compression="zstd")
    # The CSV is the coordinator's completion marker. Publish it only once both
    # candidate flags and calibration thresholds have been flushed completely.
    pending = fold / (month + ".pending")
    f.pd.DataFrame(cuts).to_csv(pending, index=False)
    pending.replace(fold / (month + ".csv"))
    print("Fresh masks", stage, month, len(data), flush=True)


def join_family(stage):
    """Concatenate regenerated monthly signals and thresholds before a candidate selection step."""
    f = inputs()
    fold = FRESH / stage
    data = f.pd.concat(
        [f.pd.read_parquet(fold / (m + ".parquet")) for m in f.MONTHS], ignore_index=True
    )
    cuts = f.pd.concat([f.pd.read_csv(fold / (m + ".csv")) for m in f.MONTHS], ignore_index=True)
    assert data.available_at.is_unique and data.available_at.is_monotonic_increasing
    tag = "core_upper" if stage == "core" else f"{stage}_upper_Roll_original_ols_none_none"
    data.to_parquet(FRESH / (tag + ".parquet"), index=False, compression="zstd")
    cuts.to_csv(FRESH / (tag + "_thresholds.csv"), index=False)


def run_month(stage, month):
    """Coordinate independent 2025 fold workers and apply the registered models for one month."""
    import msvcrt

    f = inputs()
    # Windows releases this one-byte lock if a worker exits. Readers never treat
    # an intermediate file as a complete batch or compute the same fold twice.
    with (FRESH / (month + ".lock")).open("a+b") as handle:
        if not handle.seek(0, os.SEEK_END):
            handle.write(b"0")
            handle.flush()
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(3)
        try:
            if stage == "core" and (BASE / "is_execution_done.json").exists():
                stages = ("core", "wavelet", "scale", "hmm")
                f.vintage = lru_cache(maxsize=2)(f.vintage)
                native_grid = f.native.native_grid
                last_grid = []

                def shared_grid(folds):
                    """Validate a fold's 27 model series once for all overlays on that clock."""
                    if not last_grid or last_grid[0] is not folds:
                        last_grid[:] = [folds, native_grid(folds)]
                    return last_grid[1]

                f.native.native_grid = shared_grid
            else:
                stages = (stage,)
            for name in stages:
                if not (FRESH / name / (month + ".csv")).exists():
                    feature_month(name, month)
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def select():
    """Rank the 2025 funded accounts and write development-period scorecards."""
    inputs()
    import choose_replacement as ranking

    assert (BASE / "is_execution_done.json").exists()
    for stage in ("core", "wavelet", "scale", "hmm"):
        join_family(stage)
    ranking.OUT, ranking.HERE = IS_OUT, FRESH
    ranking.main()


def freeze_selected():
    """Register the development ranking and active comparison rule before opening OOS."""
    inputs()
    import freeze_selection as register

    register.OLD, register.DEST = IS_OUT, OOS_OUT
    register.main()
    path = OOS_OUT / "selection_from_2025.json"
    (BASE / "freeze.sha256").write_text(sha(path) + "\n", encoding="ascii")
    print("Fresh 2025 policy sealed", sha(path), flush=True)


def freeze():
    """Preserve the original combined selection-and-freeze command for earlier callers."""
    select()
    freeze_selected()


def forward():
    """Run only the frozen rules on 2026, using new upper alarms and rebuilt physical prices."""
    f = inputs()
    import upper_test as execution_test
    import upper_alarm as alarm
    import shutil

    digest = (BASE / "freeze.sha256").read_text(encoding="ascii").strip()
    assert digest == sha(OOS_OUT / "selection_from_2025.json")
    # The official entry point checks the raw feed hash and every 2025 alarm/cutoff
    # before publishing 2026. Give it a private feed descriptor and the two newly
    # rebuilt inputs, without editing the shared physical/model output tree.
    feed = FORWARD_DIR / "feed"
    for rel in ("raw/1m.parquet", "anchors/1m/Roll_original.parquet"):
        source = MODEL / rel
        dest = feed / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                os.link(source, dest)
            except OSError:
                shutil.copyfile(source, dest)
        assert dest.samefile(source) or sha(dest) == sha(source)
    receipt = {
        "raw_sha256": sha(MODEL / "raw/1m.parquet"),
        "roll_ols_sha256": sha(MODEL / "anchors/1m/Roll_original.parquet"),
    }
    (feed / "final_oos_feed_1m.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    alarm.HERE, alarm.IS, alarm.OUT, alarm.DATA = FORWARD_DIR, FRESH, OOS_OUT / "upper", feed
    alarm.main()
    physical = FORWARD_DIR / "physical.parquet"
    if not physical.exists():
        try:
            os.link(MARKET / "physical.parquet", physical)
        except OSError:
            shutil.copyfile(MARKET / "physical.parquet", physical)
    execution_test.HERE, execution_test.WORK, execution_test.OUT = (
        FORWARD_DIR,
        BASE / "work",
        alarm.OUT,
    )
    execution_test.compute()
    checks = f.pd.read_csv(alarm.OUT / "entry_checks_by_month.csv")
    assert checks.selected_passing_minutes.sum() == 0, (
        "At least one OOS signal requires a funded follow-through."
    )
    new_2025 = f.pd.read_csv(IS_OUT / "monthly.csv")
    new_2026 = f.pd.read_csv(alarm.OUT / "monthly_strategy_pnl.csv")
    rows = [
        dict(
            month=r.month,
            net_usd=r.incremental_pnl_usd,
            entries=int(r.substitutions),
            active_net_usd=r.incremental_pnl_usd,
            active_entries=int(r.substitutions),
        )
        for r in new_2025.itertuples()
    ]
    rows.extend(
        dict(
            month=r.month,
            net_usd=0.0,
            entries=0,
            active_net_usd=r.strategy_net_usd,
            active_entries=int(r.strategy_entries),
        )
        for r in new_2026.itertuples()
    )
    assert len(rows) == 23 and sha(OOS_OUT / "selection_from_2025.json") == digest
    f.pd.DataFrame(rows).to_csv(BASE / "monthly_normalized.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "command",
        choices=["execution", "month", "select", "freeze-selected", "freeze", "forward", "join"],
    )
    ap.add_argument("--stage", choices=["core", "wavelet", "scale", "hmm"])
    ap.add_argument("--month")
    ap.add_argument("--await-ready", action="store_true")
    args = ap.parse_args()
    start()
    if args.command == "execution":
        execution()
    elif args.command == "month":
        if args.await_ready:
            from supervise import METHODS, MONTHS

            while not all(
                (MODEL / "fits/1m" / factor / (m + suffix)).is_file()
                for m in MONTHS
                for factor in METHODS
                for suffix in (".json", ".parquet")
            ):
                time.sleep(5)
        run_month(args.stage, args.month)
    elif args.command == "join":
        join_family(args.stage)
    elif args.command == "freeze":
        freeze()
    elif args.command == "select":
        select()
    elif args.command == "freeze-selected":
        freeze_selected()
    else:
        forward()
