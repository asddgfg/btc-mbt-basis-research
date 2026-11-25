"""Validate regenerated market minutes and route the production physical-tape builder to this run."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
WORK = RUN.parent
BASE = WORK / "btc_mbt_2025_2026"
MARKET = RUN / "market"
FRESH = MARKET / "engine_r216"
SOURCE = Path(os.environ["BTC_MBT_REFERENCE_ROOT"]).expanduser().resolve()
DEPS = Path(os.environ.get("BTC_MBT_DEPS") or (SOURCE / ".deps")).expanduser().resolve()
sys.path.insert(0, str(DEPS))
import pandas as pd


def fingerprint(path):
    """Hash a file in bounded memory so the registered input can be independently identified."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_receipt(path, values):
    """Publish a complete stage marker after all dependent files are durable."""
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    os.replace(tmp, path)


def market_receipt():
    """Compare every official paired input cell against the archived feed after rebuilding from raw."""
    prior = BASE / "engine_r216"
    paths = sorted((FRESH / "paired").glob("*.parquet"))
    # The provider archive extends beyond the registered research release. Match
    # its exclusive cutoff even for overnight wall-clock placeholders.
    cutoff = pd.Timestamp("2026-11-21", tz="UTC")
    final = paths[-1]
    tape = pd.read_parquet(final)
    if (tape.index >= cutoff).any():
        part = final.with_suffix(".part")
        tape.loc[tape.index < cutoff].to_parquet(part, index=True, compression="zstd")
        os.replace(part, final)
    for name, col in (("chain.csv", "session_end_date"), ("bridges.csv", "session")):
        table = pd.read_csv(FRESH / name)
        active = pd.to_datetime(table[col]).lt(cutoff.tz_localize(None))
        if not active.all():
            part = (FRESH / name).with_suffix(".part")
            table.loc[active].to_csv(part, index=False)
            os.replace(part, FRESH / name)
    if [p.name for p in paths] != sorted(p.name for p in (prior / "paired").glob("*.parquet")):
        raise ValueError("Different months in the new and original market tapes")
    months = []
    for path in paths:
        fresh = pd.read_parquet(path)
        old = pd.read_parquet(prior / "paired" / path.name)
        same_keys = fresh.index.equals(old.index) and fresh.columns.equals(old.columns)
        changed = {}
        if same_keys:
            for col in fresh.columns:
                if not fresh[col].equals(old[col]):
                    same = fresh[col].eq(old[col]) | (fresh[col].isna() & old[col].isna())
                    if not same.all():
                        changed[col] = int((~same).sum())
        months.append(
            dict(
                month=path.stem,
                rows=len(fresh),
                first=fresh.index[0],
                last=fresh.index[-1],
                same_index_and_schema=same_keys,
                changed_cells_by_column=changed,
                sha256=fingerprint(path),
            )
        )
    reference = {
        n: fingerprint(BASE / "combined" / n)
        for n in ("contracts.json", "schedules.json", "coverage.json")
    }
    source = [
        path
        for glob in ("bars/*.csv.gz", "early_sessions/*.json")
        for path in (BASE / "combined").glob(glob)
    ]
    source += list((BASE / "coinbase").glob("BTC-USD_*.parquet"))
    file_hashes = {p.relative_to(BASE).as_posix(): fingerprint(p) for p in sorted(source)}
    save_receipt(MARKET / "input_files.json", dict(metadata=reference, raw_files=file_hashes))
    save_receipt(
        FRESH / "ready.json",
        dict(
            engine_sha256=fingerprint(BASE / "engine_market.py"),
            upstream="locally stored Coinbase spot and combined individual CME MBT raw bars",
            rows=sum(r["rows"] for r in months),
            months=months,
        ),
    )
    save_receipt(
        FRESH / "cutoff_ready.json",
        dict(
            exclusive=str(cutoff),
            rows=sum(r["rows"] for r in months),
            matched_rows=all(
                r["same_index_and_schema"] and not r["changed_cells_by_column"] for r in months
            ),
        ),
    )
    print(
        "paired:",
        len(months),
        sum(r["rows"] for r in months),
        "different:",
        [
            (r["month"], r["changed_cells_by_column"])
            for r in months
            if not r["same_index_and_schema"] or r["changed_cells_by_column"]
        ],
        flush=True,
    )


def physical():
    """Run the updated production execution clock on the newly built prices and liquidity."""
    # A trial partition may extend through the data vendor's last raw date.
    # Consume only liquidity computed from the exact registered market cutoff.
    target = FRESH / "paired/2026-11.parquet"
    expected_hash = fingerprint(target)
    proof = RUN / "upstream/liquidity_ready.json"
    while True:
        if proof.exists():
            readiness = json.loads(proof.read_text(encoding="utf-8-sig"))
            november = readiness.get("months", {}).get("2026-11", {})
            if november.get("rows") == 28800 and november.get("paired_sha") == expected_hash:
                break
        if os.environ.get("BTC_MBT_ORDERED_WORKFLOW") == "1":
            raise ValueError(
                f"Liquidity receipt does not certify the registered price tape: {proof}"
            )
        time.sleep(4)
    sys.path.insert(0, str(WORK / "btc_forward_2026"))
    import physical_inputs as build

    # The native builder saves its coverage outside HERE and takes execution inputs
    # from NATIVE. Give both destinations an isolated, matching directory layout.
    sandbox = MARKET / "stage"
    here = sandbox / "work/btc_forward_2026"
    here.mkdir(parents=True, exist_ok=True)
    (sandbox / "outputs").mkdir(exist_ok=True)
    build.NATIVE = FRESH
    build.HERE = here
    build.build()
    verification = {}
    for n in ("physical.parquet", "roll_ols.parquet"):
        dest = MARKET / n
        os.replace(here / n, dest)
        fresh = pd.read_parquet(dest)
        old = pd.read_parquet(WORK / "btc_forward_2026" / n)
        if not fresh.index.equals(old.index) or list(fresh.columns) != list(old.columns):
            raise ValueError(f"Changed execution schema or clock for {n}")
        fields = {}
        for c in fresh:
            if fresh[c].equals(old[c]):
                continue
            eq = fresh[c].eq(old[c]) | (fresh[c].isna() & old[c].isna())
            if not eq.all():
                fields[c] = int((~eq).sum())
        verification[n] = dict(
            rows=len(fresh), changed_cells_by_column=fields, sha256=fingerprint(dest)
        )
        del fresh, old
    save_receipt(MARKET / "physical_ready.json", verification)
    print("physical:", verification, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["market", "physical"])
    (market_receipt if parser.parse_args().stage == "market" else physical)()
