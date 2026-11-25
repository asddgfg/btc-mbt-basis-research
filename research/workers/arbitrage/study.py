"""Isolated pure-arbitrage recalibration and ledger replay on freshly constructed BTC/MBT tapes."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from functools import lru_cache
from types import FunctionType

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
WORK = RUN.parent
ROOT = WORK.parent
BTC = WORK / "btc_mbt_2025_2026"
SIGNAL = BTC / "improved_pdf_retest/stage2/roll_until_return/signal_price_open"
REF = Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "jit"))
sys.path[:0] = [
    str(Path(os.environ.get("BTC_MBT_DEPS") or (REF / ".deps")).expanduser().resolve()),
    str(REF),
    str(WORK / "btc_extension_2025"),
    str(BTC / "generated"),
    str(WORK / "eth_component_selection"),
    str(BTC / "dynamic_code"),
    str(BTC),
]
import numpy as np
import pandas as pd
import signals as models
import dynamic_forecast as fc
import massive_overlays as overlays
import long_account as account
from btc_mbt.signals.wavelet import full_sym4
from signal_inputs import centers
from _mbt_planner import plan_target

FRESH = RUN / "upstream/dynamic_data"
FIT = FRESH / "fits/1m"
RAW = FRESH / "raw/1m.parquet"
DATA = RUN / "market/physical.parquet"
IS = tuple(f"2025-{i:02d}" for i in range(3, 13))
OOS = tuple(f"2026-{i:02d}" for i in range(1, 12))
SCALES = list(models.SCALES)


def write_json(data, name):
    """Atomically publish provenance only after all checks for a month have finished."""
    p = HERE / name
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".pending")
    tmp.write_text(
        json.dumps(
            data, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)
        ),
        encoding="utf8",
    )
    tmp.replace(p)


def sha(path):
    """Hash a finished artifact without loading it all into memory."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def economic_tape(year):
    """Recompute the physical crossing, frozen hedge and cost gates before any signal filter."""
    fields = [
        "interval_start",
        "available_at",
        "date",
        "trade_session",
        "contract",
        "block",
        "beta_prior",
        "etf_open",
        "etf_close",
        "futures_open",
        "futures_close",
        "can_enter",
        "decision_open",
        "close_observed",
    ]
    frame = pd.read_parquet(DATA, columns=fields)
    # Excursion ids of 2025 match the historical population starting in January.
    # Building on the full tape also carries the actual observed prefix into 2026.
    frame = frame.loc[frame.date.dt.year.le(year)].reset_index(drop=True)
    if year == 2025:
        # The historic 2025 deployment release was made at 21:00 UTC on December 31.
        frame = frame.loc[frame.available_at.le("2025-12-31 21:00")].copy()
    e, b, c, room = centers(frame, frame.beta_prior.to_numpy(), -1)
    frame = frame.assign(event_id=e, fixed_hedge=b, frozen_center_log=c, estimated_room_bp=room)
    t = frame.loc[frame.trade_session & frame.date.dt.year.eq(year)].copy().reset_index(drop=True)
    t["market_open"] = True
    t["settle"] = t.date.ne(t.date.shift(-1))
    t["excursion_start"] = (
        t.index.to_series()
        .where(t.event_id.ge(0))
        .groupby(t.event_id)
        .transform("first")
        .fillna(-1)
        .astype(int)
    )
    t["excursion_start"] = t.excursion_start.where(t.event_id.ge(0), -1)
    gap = t.estimated_room_bp * (1 + t.fixed_hedge) / 1e4
    _, legacy = account.coverage(t.etf_close, t.futures_close, t.fixed_hedge, gap, 0.001, 0.50)
    tariff = np.select(
        [t.available_at.lt("2025-02-01"), t.available_at.lt("2026-07-01")],
        [1.87, 2.02],
        default=2.01,
    )
    _, primary = account.coverage(t.etf_close, t.futures_close, t.fixed_hedge, gap, 0.006, tariff)
    t["estimated_cost_bp"] = legacy
    t["legacy_edge_bp"] = t.estimated_room_bp - legacy
    t["primary_edge_bp"] = t.estimated_room_bp - primary
    return t


def named_book(t):
    """Build the native per-symbol open/settlement arrays on the replay's actual CME minutes."""
    meta = (
        pd.DataFrame(
            json.loads((BTC / "combined/contracts.json").read_text(encoding="utf-8-sig"))[
                "contracts"
            ]
        )
        .set_index("contract")
        .sort_values("last_trade_date")
    )
    expiry = (
        pd.to_datetime(meta.last_trade_date.astype(str) + " 16:00")
        .dt.tz_localize("Europe/London")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
    )
    deadlines = pd.DataFrame(
        {
            "expiry": expiry,
            "stop_entry_at": expiry - pd.Timedelta(minutes=10),
            "start_exit_at": expiry - pd.Timedelta(minutes=10),
        }
    )
    held = set(t.contract)
    relevant = [v for j, v in enumerate(meta.index) if v in held or j and meta.index[j - 1] in held]
    ends = t.available_at.reset_index(drop=True)
    starts = pd.DatetimeIndex(t.interval_start)
    q = {}
    f = t.etf_close.notna() & t.etf_open.notna()
    q["BTC-USD"] = {
        "open": t.etf_open.to_numpy(),
        "open_eligible": f.to_numpy(),
        "mark": t.etf_close.ffill().to_numpy(),
        "mark_asof": ends.where(f).ffill().to_numpy("datetime64[ns]"),
    }
    for symbol in relevant:
        raw = pd.read_csv(
            BTC / "combined/bars" / (symbol + ".csv.gz"),
            usecols=["time", "open", "close", "volume"],
        )
        raw.index = pd.to_datetime(raw.time, utc=True).dt.tz_localize(None)
        r = raw.loc[raw.volume.gt(0)].reindex(starts).reset_index(drop=True)
        before = t.interval_start.lt(expiry[symbol])
        open_ = r.open.where(before)
        mark = r.close.ffill().where(t.interval_start.le(expiry[symbol]))
        fresh = open_.notna() & mark.notna()
        settlement = (
            r.close.groupby(t.date).transform("last").where(t.settle & ends.le(expiry[symbol]))
        )
        q[symbol] = {
            "open": open_.to_numpy(),
            "open_eligible": fresh.to_numpy(),
            "mark": mark.to_numpy(),
            "mark_asof": ends.where(fresh).ffill().to_numpy("datetime64[ns]"),
            "settlement": settlement.to_numpy(),
        }
    return q, {}, deadlines


def calc_month(month, fold, raw, common, allfits=None, recipe=None):
    """Build original negative-side alarms with pre-deployment calibration and matched candidate clocks."""
    f = fold.reset_index(drop=True).copy()
    r = raw.set_index("row_id").loc[f.row_id].reset_index()
    assert f.available_at.equals(r.available_at)
    f["spot_close"] = r.log_etf
    f["future_close"] = r.log_futures
    for col in ("spot_volume", "future_volume", "spot_return", "future_return", "beta_prior"):
        f[col] = r[col]
    f["liquidity_etf"] = r.CS_etf
    f["liquidity_futures"] = r.CS_futures
    dep = f.role.eq("deploy")
    cal = f.role.eq("cal")
    fit = f.role.eq("fit")
    assert f.loc[fit, "date"].nunique() == 40 and f.loc[cal, "date"].nunique() == 20
    assert (
        f.loc[fit, "date"].max()
        < f.loc[cal, "date"].min()
        <= f.loc[cal, "date"].max()
        < f.loc[dep, "date"].min()
    )
    out = pd.DataFrame({"available_at": f.loc[dep, "available_at"]}).reset_index(drop=True)
    cuts = []

    def add(name, value, active, hist=None, sign=None, state=None):
        """Calibrate the lower tail on the matched historical population only."""
        mask, rows = models.crossing(
            value, active, f.role, states=state, history=hist, require_negative=sign
        )
        out[name] = mask[dep].to_numpy()
        cuts.extend(dict(month=month, case=name, **row) for row in rows)

    if allfits is not None:
        for fac, frame in allfits.items():
            for model in models.MODELS:
                add("core__" + fac + "__" + model, frame["innovation_" + model], common)
    inn = f.innovation_classical
    wave = overlays.wavelet_scores(f, inn)
    detail = full_sym4(f, inn)
    target = dep | cal
    np.testing.assert_allclose(detail[target], wave.sym4_1[target], rtol=0, atol=0, equal_nan=True)
    waveready = common & inn.notna() & np.isfinite(wave).all(axis=1)
    if allfits is not None:
        add("wave__unrestricted", inn, common)
        add("wave__shared", inn, waveready)
        for key in wave:
            add("wave__" + key, wave[key], waveready)
    scales = overlays.ddivf_scores(f, detail, 1).rename(
        columns={"scaled": "ddivf", "centered": "ddivf_centered"}
    )
    scaleready = waveready & np.isfinite(scales[SCALES]).all(axis=1)
    if allfits is not None:
        add("scale__sym4", detail, waveready)
        add("scale__shared", detail, scaleready)
        for k in SCALES:
            add("scale__" + k, scales[k], scaleready, sign=detail)
        states, hmm = models.state_labels(f, detail)
        shared = scaleready & states.notna().all(axis=1)
        add("hmm__unrestricted", scales["rolling"], scaleready, sign=detail)
        add("hmm__shared", scales["rolling"], shared, sign=detail)
        for k in states:
            add("hmm__" + k, scales["rolling"], shared, sign=detail, state=states[k])
    else:
        if recipe["hmm"] != "none" or recipe["scale"] != "rolling" or recipe["wave"] != "sym4_1":
            raise ValueError(
                "This OOS application requires the explicitly registered winning CS/Sym4/rolling branch"
            )
        add("frozen", scales["rolling"], scaleready, sign=detail)
    return out, cuts


MONTH_FIELDS = [
    "row_id",
    "log_futures",
    "log_etf",
    "CS_etf",
    "CS_futures",
    "spot_volume",
    "future_volume",
    "spot_return",
    "future_return",
    "beta_prior",
    "available_at",
]


def cuts_month(month, reference=False):
    """Recompute 27 and downstream masks from one freshly trained set of nine folds."""
    src = BTC / "dynamic_data" if reference else FRESH
    folds = {
        fac: pd.read_parquet(src / "fits/1m" / fac / (month + ".parquet")).reset_index(drop=True)
        for fac in models.FACTORS
    }
    end = pd.Timestamp("2025-12-31 21:00")
    folds = {k: f[f.available_at.le(end)].reset_index(drop=True) for k, f in folds.items()}
    _, common = models.native_grid(folds)
    folded = folds["CS"]
    raw = pd.read_parquet(
        src / "raw/1m.parquet",
        columns=MONTH_FIELDS + ["grid_valid"],
        filters=[
            ("row_id", ">=", int(folded.row_id.min())),
            ("row_id", "<=", int(folded.row_id.max())),
        ],
    )
    static = raw.set_index("row_id").loc[folded.row_id, "grid_valid"].reset_index(drop=True)
    np.testing.assert_array_equal(static, common)
    table, cuts = calc_month(month, folded, raw, common, folds)
    dest = HERE / ("validation" if reference else "is_alarms")
    dest.mkdir(exist_ok=True)
    table.to_parquet(dest / (month + ".parquet"), index=False, compression="zstd")
    pd.DataFrame(cuts).to_csv(dest / (month + ".csv"), index=False)
    print(
        "alarms",
        month,
        len(table),
        "created",
        str((dest / (month + ".parquet")).resolve()),
        "visible",
        sorted(p.stem for p in dest.glob("*.csv")),
        flush=True,
    )


def locked_cuts(month):
    """Claim a month once when independent prior-only fits finish; publish its cutoff table last."""
    ready = HERE / "is_alarms" / (month + ".csv")
    locks = HERE / "locks"
    locks.mkdir(exist_ok=True)
    lock = locks / (month + ".lock")
    while not ready.exists():
        try:
            handle = lock.open("x")
        except FileExistsError:
            time.sleep(5)
            continue
        try:
            with handle:
                handle.write(str(os.getpid()))
            if not ready.exists():
                cuts_month(month)
        finally:
            lock.unlink(missing_ok=True)


def fee_calendar_run(t, book, sig, scenario, folder):
    """Replay either audited year with its dated tariff and observed clearing-session count."""
    return account.run(
        t,
        book,
        sig,
        "pure",
        scenario,
        folder,
        fee_type=account.CalendarFees,
        expected_sessions=None,
    )


def signals_for_account(t, alarms, case):
    """Join causal tail alerts to economic excursions and the common executable quote clock."""
    sig = pd.DataFrame({"available_at": t.available_at})
    sig["lower_signal"] = t.available_at.map(alarms[case]).eq(True) & t.can_enter & t.event_id.ge(0)
    for name, source in [
        ("event", "event_id"),
        ("beta", "fixed_hedge"),
        ("center", "frozen_center_log"),
        ("room_bp", "estimated_room_bp"),
    ]:
        sig["lower_" + name] = t[source]
        sig["upper_" + name] = np.nan
    sig["upper_signal"] = False
    return sig


def register_oos_fits(recipe):
    """Apply the frozen classical-filter algorithm on trailing training windows ending before calibration."""
    assert (HERE / "frozen_2025.json").is_file()
    method = recipe["factor"]
    needed = (recipe["model"], "ols")
    raw = pd.read_parquet(RAW)
    raw = pd.concat([raw, pd.read_parquet(FRESH / "anchors/1m" / (method + ".parquet"))], axis=1)
    windows = fc.calendar(raw, list(OOS))
    for m, dates in windows.items():
        if dates is None:
            raise ValueError(f"Missing dates for {m}")
        dest = HERE / "oos_fits" / (m + ".parquet")
        g = raw.loc[raw.date.between(dates[0][0], dates[2][-1])].copy()
        then = time.monotonic()
        fc.one(g, method, 1, dates, dest, need=needed)
        fold = pd.read_parquet(dest)
        active = raw.set_index("row_id").loc[fold.row_id, "grid_valid"].reset_index(drop=True)
        active &= fold.joint_observed & np.isfinite(fold["innovation_" + recipe["model"]])
        month, cuts = calc_month(m, fold, raw, active, recipe=recipe)
        out = HERE / "oos_alarms"
        out.mkdir(exist_ok=True)
        month.to_parquet(out / (m + ".parquet"), index=False, compression="zstd")
        pd.DataFrame(cuts).to_csv(out / (m + ".csv"), index=False)
        print(
            "out_of_sample",
            m,
            int(month.frozen.sum()),
            "seconds",
            round(time.monotonic() - then, 2),
            flush=True,
        )


def joined(directory, months):
    """Merge only deployment rows after checking that each causal fold occurs once."""
    table = pd.concat(
        [pd.read_parquet(directory / (m + ".parquet")) for m in months], ignore_index=True
    )
    return table.set_index("available_at", verify_integrity=True).sort_index()


def normalized(ledger):
    """Report realised and marked monthly P&L, with a separate entry count by entry timestamp."""
    months = pd.read_csv(ledger / "monthly.csv")
    trades = pd.read_csv(ledger / "trades.csv")
    entered = pd.to_datetime(trades.entry_at).dt.strftime("%Y-%m").value_counts()
    months["entries"] = months.month.map(entered).fillna(0).astype(int)
    return months.rename(columns={"mtm_net_usd": "net_usd"})[
        ["month", "net_usd", "entries", "closed_active_usd", "spot_qty", "mbt_lots"]
    ]


def replay_native_case(t, book, first, initial, policy, hurdle, folder, compact=True):
    """Run the registered close-fill research account with its original plan, sizing and cash checks."""
    import ast
    from tempfile import TemporaryDirectory

    staged = policy != "full"
    runner_path = SIGNAL / (
        "staged9/staged_close_account.py" if staged else "signal_close_account.py"
    )
    env = dict(
        pd=pd,
        np=np,
        json=json,
        INITIAL=float(initial),
        ROLL_BY_DEADLINE=True,
        MULT=0.1,
        MARGIN=0.5,
        LOT=1e-8,
        BUDGET=0.10,
        BUFFER=0.005,
        PLAN=plan_target,
        fillprice=account.adverse,
        DEST=folder,
        POLICY=policy,
    )
    if staged:
        path = SIGNAL / "staged9/staged_policy.py"
        children = ast.parse(path.read_text(encoding="utf-8-sig"))
        fn = next(
            node
            for node in children.body
            if isinstance(node, ast.FunctionDef) and node.name == "child_plan"
        )
        src = ast.get_source_segment(path.read_text(encoding="utf-8-sig"), fn)
        check = "if m['room']<m['cost']:"
        assert src.count(check) == 1

        def screen(s, f, b, center, amount):
            """Estimate gross convergence and round-trip cost at this candidate fill."""
            gap = center - (np.log(s) - b * np.log(f))
            room, cost = account.coverage(s, f, b, gap, 0.001, 0.5)
            return {"room": room, "cost": cost}

        env.update(screen=screen, HURDLE=hurdle)
        exec(src.replace(check, "if m['room']-m['cost']<HURDLE:"), env)
    src = runner_path.read_text(encoding="utf-8-sig")
    if compact:
        # On this BTC account a flat minute between candidate timestamps has no inventory,
        # outstanding instructions, dividends, fees or variation margin. Daily last rows
        # and every occupied minute remain in the account; order market_index stays original.
        # The unabridged property test below is kept separate from the actual funded ledger.
        assert not book[1]
        compressed = """    checkpoint=np.flatnonzero(candidate | np.r_[dayids[1:]!=dayids[:-1], True])
    visited=[]
    def steps():
        i=0
        while i<n:
            visited.append(i)
            yield i
            if live is not None:
                i+=1
            else:
                pos=checkpoint.searchsorted(i,side='right')
                i=checkpoint[pos] if pos<len(checkpoint) else n
    endmarks=ends.to_numpy()
    for i in steps():"""
        changes = [
            ("    for i in range(n):", compressed),
            ("ends.to_numpy()[i]", "endmarks[i]"),
            ("equity.append((ends[i],nav", "equity.append((endmarks[i],nav"),
            ("nav.nav.groupby(t.date.to_numpy())", "nav.nav.groupby(t.date.to_numpy()[visited])"),
            ("float(nav.etf_shares.ne(0).mean())", "float(nav.etf_shares.ne(0).sum()/n)"),
        ]
        for old, new in changes:
            assert src.count(old) == 1, old
            src = src.replace(old, new)
    exec(compile(src, str(runner_path), "exec"), env)
    t["fresh_candidate"] = first
    stats = env["run"](t, book, "fresh")
    trades = pd.read_csv(folder / "trades.csv")
    stats["closed_net_usd"] = float(trades.loc[trades.closed.eq(True), "net_yuan"].sum())
    daily = pd.read_csv(folder / "daily.csv")["return"]
    stats["sharpe_rf0"] = (
        float(np.sqrt(252) * daily.mean() / daily.std(ddof=1)) if daily.std(ddof=1) > 0 else np.nan
    )
    return stats


def select_2025():
    """Run the archival flat-fee experiments and the current turnover-cost comparison independently."""
    alarms = joined(HERE / "is_alarms", IS)
    t = economic_tape(2025)
    book = named_book(t)
    replay_identity = {
        "physical": sha(DATA),
        "orchestrator": sha(Path(__file__)),
        "base": sha(SIGNAL / "signal_close_account.py"),
        "staged": sha(SIGNAL / "staged9/staged_close_account.py"),
    }
    strict = t.can_enter & t.event_id.ge(0)
    cache = {}
    scores = []
    cutoff_ok = t.available_at.lt(t.contract.map(book[2].stop_entry_at))

    def measure(case, policy, hurdle, capital, clock="executable"):
        """Register a funding replay for the first admissible minute of each spread excursion."""
        signal = t.available_at.map(alarms[case]).eq(True) & t.event_id.ge(0)
        # The published first grid uses raw known bars before the delivery cutoff. Follow-up
        # order-policy experiments explicitly additionally require an executable minute close.
        cond = t.close_observed if clock == "original" else strict
        elig = signal & cond & cutoff_ok & t.legacy_edge_bp.ge(hurdle)
        first = elig & ~t.event_id.where(elig).duplicated()
        index = np.flatnonzero(first)
        lineage = hashlib.sha256(index.tobytes()).hexdigest()
        key = (capital, policy, hurdle if policy != "full" else 0, lineage)
        if key not in cache:
            dest = HERE / "selection_ledgers" / f"{case}_{policy}_{hurdle}_{capital}_{clock}"
            fingerprint = dict(
                replay_identity,
                first_admissions=lineage,
                capital=capital,
                policy=policy,
                hurdle=hurdle,
            )
            cache[key] = (dest, index, fingerprint)
        path = str(cache[key][0])
        scores.append(
            dict(
                case=case,
                policy=policy,
                hurdle_bp=hurdle,
                capital=capital,
                clock=clock,
                candidate_minutes=int(elig.sum()),
                distinct_events=len(index),
                ledger=path,
                primary_admitted_minutes=int(
                    (signal & strict & t.primary_edge_bp.ge(hurdle)).sum()
                ),
            )
        )

    for c in alarms:
        if c.startswith("core__"):
            measure(c, "full", 0, 100000, "original")
    for c in ["core__CS__classical", "core__OHL__learned", "core__OHLC__ols"]:
        for p in ["full", "twap10", "spread10"]:
            measure(c, p, 0, 1000000, "original")
        for h in [0, 1, 2]:
            for p in ["full", "twap10", "spread10"]:
                measure(c, p, h, 1000000)
    for c in alarms:
        if not c.startswith("core__"):
            measure(c, "spread10", 1, 1000000)
    ranked = pd.DataFrame(scores)
    ranked.to_csv(HERE / "primary_candidates.csv", index=False)
    from audit_selection import register, compare_archived, threshold_audit

    selected_cases, bounds = register(HERE, ranked, t)
    _, fac, model = selected_cases["factor_model"].split("__")
    selected = selected_cases["hmm"]
    cuts = threshold_audit(HERE, SIGNAL, IS)
    recipe = dict(
        factor=fac,
        model=model,
        wave=selected_cases["wave"].split("__")[1],
        scale=selected_cases["scale"].split("__")[1],
        hmm="none" if selected == "hmm__unrestricted" else selected.split("__")[1],
        sizing=selected_cases["entry_policy"],
        hurdle_bp=selected_cases["entry_hurdle_bp"],
        selection_year=2025,
        capital=1000000,
        case=selected,
        rule="Registered tie break on primary fee net P&L: preserve the registered CS/Kalman/Sym4 parent, historical winning scale and omit optional HMM absent incremental improvement.",
        selection_sha=sha(HERE / "primary_candidates.csv"),
        admitted_primary_minutes=int(ranked.primary_admitted_minutes.max()),
        tie_registration_sha=sha(HERE / "tie_break_2025.json"),
        stage_scores_sha=sha(HERE / "primary_selection_by_stage.csv"),
        strongest_available_edge_bp=float(bounds["max"].max()),
        threshold_max_abs_shift=float(cuts.q_delta.abs().max()),
        threshold_row_count=len(cuts),
        candidate_configurations=len(ranked),
        distinct_native_ledgers=len(cache),
        source_end=str(t.available_at.max()),
    )
    write_json(recipe, "frozen_2025.json")
    print("PRIMARY POLICY FROZEN", recipe, flush=True)
    sig = signals_for_account(t, alarms, selected)
    for s in ["primary", "legacy"]:
        folder = HERE / "ledgers/2025" / s
        fee_calendar_run(t, book, sig, s, folder)
        normalized(folder).to_csv(
            HERE
            / ("legacy_monthly_normalized.csv" if s == "legacy" else "monthly_2025_primary.csv"),
            index=False,
        )
    # Complete the historical fee sensitivity entirely inside the development period.
    # The workflow controls when both strategies can open the held-out period.
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Release the captured alarm table before the parallel account replays.
    alarms = None
    del book, sig
    gc.collect()
    results = []
    with ProcessPoolExecutor(2, initializer=init_legacy_worker) as pool:
        futures = [pool.submit(legacy_job, job) for job in cache.values()]
        for task in as_completed(futures):
            result = task.result()
            results.append(result)
            print(
                "legacy account",
                len(results),
                "/",
                len(cache),
                result["ledger"],
                result["closed_net_usd"],
                flush=True,
            )
            pd.DataFrame(results).to_csv(HERE / "legacy_account_progress.csv", index=False)
    ranked = ranked.merge(pd.DataFrame(results), on="ledger", validate="many_to_one")
    ranked.to_csv(HERE / "selection.csv", index=False)
    again, _ = register(HERE, ranked, t, official=False)
    assert again == selected_cases
    cov = compare_archived(HERE, ranked, ROOT)
    write_json(
        dict(
            legacy_comparisons=len(cov),
            legacy_ledger_max_abs_difference=float(cov.net_difference_usd.abs().max()),
            stage_sha256=sha(HERE / "selection_by_stage.csv"),
            comparison_sha256=sha(HERE / "archived_scorecard_differences.csv"),
        ),
        "legacy_selection_summary.json",
    )


def init_legacy_worker():
    """Reuse this run's fresh in-sample quote tapes across independent counterfactual books."""
    global worker_t, worker_book
    worker_t = economic_tape(2025)
    worker_book = named_book(worker_t)


def legacy_job(job):
    """Replay one independently funded account; permit cache reuse only with its certified inputs."""
    folder, index, fingerprint = job
    done = folder / "fresh_verified.json"
    prior = json.loads(done.read_text()) if done.is_file() else {}
    if prior.get("fingerprint") == fingerprint and (folder / "trades.csv").is_file():
        stats = prior["stats"]
    else:
        mask = np.zeros(len(worker_t), dtype=bool)
        mask[index] = True
        began = time.monotonic()
        stats = replay_native_case(
            worker_t,
            worker_book,
            mask,
            fingerprint["capital"],
            fingerprint["policy"],
            fingerprint["hurdle"],
            folder,
        )
        stats["wall_seconds"] = round(time.monotonic() - began, 3)
        write_json({"fingerprint": fingerprint, "stats": stats}, done.relative_to(HERE))
    return dict(
        ledger=str(folder),
        entries=stats["entries"],
        closed=stats["closed"],
        wins=stats["wins_closed"],
        closed_net_usd=stats["closed_net_usd"],
        net_mtm_usd=stats["net_yuan"],
        sharpe=stats["sharpe_rf0"],
        drawdown=stats["max_drawdown"],
        ledger_wall_seconds=stats["wall_seconds"],
    )


def out_of_sample():
    """Read the persisted IS specification, fit/apply causal vintages and run the real OOS trade engine."""
    completed = HERE / "oos_completed.json"
    if (
        completed.exists()
        and (HERE / "monthly_normalized.csv").is_file()
        and json.loads(completed.read_text())["freeze_sha256"] == sha(HERE / "frozen_2025.json")
    ):
        return
    recipe = json.loads((HERE / "frozen_2025.json").read_text())
    register_oos_fits(recipe)
    alarms = joined(HERE / "oos_alarms", OOS)
    t = economic_tape(2026)
    book = named_book(t)
    sig = signals_for_account(t, alarms, "frozen")
    folder = HERE / "ledgers/2026/primary"
    stats = fee_calendar_run(t, book, sig, "primary", folder)
    audit = t[["date", "available_at", "primary_edge_bp", "legacy_edge_bp"]].assign(
        eligible=sig.lower_signal
    )
    audit["month"] = audit.date.dt.strftime("%Y-%m")
    audit["model_edge"] = audit.primary_edge_bp.where(audit.eligible)
    diagnostics = audit.groupby("month").agg(
        trading_minutes=("date", "size"),
        signals_before_cost=("eligible", "sum"),
        best_signal_net_room_bp=("model_edge", "max"),
    )
    diagnostics.to_csv(HERE / "oos_signal_gate.csv")
    combined = pd.concat(
        [pd.read_csv(HERE / "monthly_2025_primary.csv"), normalized(folder)], ignore_index=True
    )
    assert len(combined) == 23 and combined.month.is_unique
    combined.to_csv(HERE / "monthly_normalized.csv", index=False)
    write_json(
        dict(
            freeze_sha256=sha(HERE / "frozen_2025.json"),
            tape_sha256=sha(DATA),
            start=str(t.available_at.min()),
            end=str(t.available_at.max()),
            input_hashes={m: sha(HERE / "oos_fits" / (m + ".parquet")) for m in OOS},
            frozen_submitted_signals=int(sig.lower_signal.sum()),
            account=stats,
        ),
        "oos_completed.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["cuts", "validate", "select", "oos"])
    parser.add_argument("months", nargs="*")
    parser.add_argument(
        "--development-only",
        action="store_true",
        help="Finish 2025 and leave the frozen policy for a separate held-out run.",
    )
    args = parser.parse_args()
    if args.stage in ("cuts", "validate"):
        for m in args.months or IS:
            if args.stage == "cuts":
                locked_cuts(m)
            else:
                cuts_month(m, True)
    elif args.stage == "select":
        select_2025()
        if not args.development_only:
            out_of_sample()
    else:
        out_of_sample()
