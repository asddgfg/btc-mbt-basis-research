"""Identify the licensed study partitions without importing native model or market libraries."""

from datetime import date, timedelta
from pathlib import Path
import re

from btc_mbt.utils.artifacts import read_json, sha256_file
from .registered_coverage import REFERENCE_SHA256

BTC = Path("work/btc_mbt_2025_2026")
START = date(2024, 11, 23)
STOP = date(2026, 11, 23)
OUTRIGHT = re.compile(r"MBT[FGHJKMNQUVXZ][0-9]{2}\Z")
MANIFEST = "raw_data_manifest.json"
SCHEMA = 1


def months():
    """Yield UTC month partitions including the two partial boundary months."""
    start = START
    while start < STOP:
        end = min((start.replace(day=28) + timedelta(days=4)).replace(day=1), STOP)
        yield start, end
        start = end


def contract_directory(base):
    """Validate the registered named outright universe before deriving any file paths."""
    records = read_json(base / "combined/contracts.json")["contracts"]
    symbols = [r["contract"] for r in records]
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("Missing or duplicate contracts in the CME research directory")
    for r in records:
        symbol = r["contract"]
        if (
            not OUTRIGHT.fullmatch(symbol)
            or r.get("product_code") != "MBT"
            or r.get("trading_venue") != "XCME"
            or not re.fullmatch(r"MBT[FGHJKMNQUVXZ][0-9]{1,2}", r["ticker"])
        ):
            raise ValueError(f"Invalid CME MBT outright in directory: {symbol}")
    return sorted(records, key=lambda r: r["contract"])


def expected_partitions(base):
    """List spot months, dated CME metadata and one raw partition for every contract."""
    records = contract_directory(base)
    metadata = [Path(name) for name in REFERENCE_SHA256]
    for name, expected in REFERENCE_SHA256.items():
        if sha256_file(base / name) != expected:
            raise ValueError(f"Registered calendar or catalog changed: {name}")
    return {
        "metadata": [*metadata, Path("combined/coverage.json")],
        "coinbase": [Path("coinbase", f"BTC-USD_{lo:%Y-%m}.parquet") for lo, _ in months()],
        "mbt": [Path("combined/bars", r["contract"] + ".csv.gz") for r in records],
    }


def verify_raw_bundle(path: Path) -> dict[Path, Path]:
    """Validate the sealed download and map registered workspace names to actual bundle files."""
    root = Path(path).resolve(strict=True)
    record = read_json(root / MANIFEST)
    if (
        record.get("schema") != SCHEMA
        or record.get("start") != START.isoformat()
        or record.get("stop_exclusive") != STOP.isoformat()
        or record.get("source") not in {"archive", "network"}
    ):
        raise ValueError(f"Unrecognized raw bundle: {root}")
    expected = {p.as_posix() for group in expected_partitions(root).values() for p in group}
    hashes = record.get("files", {})
    if expected != set(hashes):
        raise ValueError(
            "Raw manifest does not match its spot months, contract universe and calendars"
        )
    actual = {}
    for name in sorted(expected):
        file = (root / name).resolve(strict=True)
        if not file.is_relative_to(root) or not file.is_file() or sha256_file(file) != hashes[name]:
            raise ValueError(f"Changed or invalid raw partition: {name}")
        actual[BTC / name] = file
    return actual
