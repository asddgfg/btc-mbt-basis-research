"""Historical CLI and import paths for the packaged market-tape builder."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = ROOT.parents[1] / "outputs/btc_mbt_project/src"
if source.is_dir():
    sys.path.insert(0, str(source))

from btc_mbt.market.bars import PRICE, check_bars, load_sources
from btc_mbt.market.calendar import ONE, calendar_minutes, inferred_pre24_sessions, published_crypto_maintenance
from btc_mbt.market.contracts import contract_chain
from btc_mbt.market.tape import make_market as _make_market, signal_marks
from btc_mbt.utils.artifacts import read_json


def make_market(base, coinbase, dest, stop=None, preview=False):
    """Supply the local coverage calendar and preserve the original CLI and defaults."""
    coverage = None
    if not preview:
        from engine_coverage_gate import in_sample_audit
        coverage = in_sample_audit
    return _make_market(base, coinbase, dest, stop, preview, coverage_audit=coverage)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--massive", type=Path, default=ROOT / "massive")
    p.add_argument("--coinbase", type=Path, default=ROOT / "coinbase")
    p.add_argument("--out", type=Path, default=ROOT / "engine")
    p.add_argument("--stop", help="Exclusive UTC date.")
    p.add_argument(
        "--preview",
        action="store_true",
        help="Build a diagnostic prefix from already received contracts.",
    )
    args = p.parse_args()
    mapping, bridges = make_market(
        args.massive, args.coinbase, args.out, args.stop, args.preview
    )
    print(f"{len(mapping)} sessions, {len(bridges)} contract changes")
