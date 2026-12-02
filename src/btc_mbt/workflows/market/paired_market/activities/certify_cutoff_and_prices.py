"""Apply the release cutoff to a private copy, then compare minute rows to the oracle."""

from ...utils import native_io
import os
import shutil


def certify_cutoff_and_prices(ctx):
    """Apply the release cutoff to a private copy, then compare minute rows to the oracle."""
    market = ctx.study / "market"
    built, released = market / "paired_build", market / "engine_r216"
    # The historical cutoff worker may replace the November file, chain and bridges.
    # Publish via independent names so all producer checkpoints remain immutable on retry.
    for source in [
        built / "chain.csv",
        built / "bridges.csv",
        *sorted((built / "paired").glob("*.parquet")),
    ]:
        dest = released / source.relative_to(built)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".publishing")
        temp.unlink(missing_ok=True)
        try:
            os.link(source, temp)
        except OSError:
            shutil.copyfile(source, temp)
        temp.replace(dest)
    ctx.worker("market_stages.py", "market")
    if not ctx.read("market/engine_r216/cutoff_ready.json")["matched_rows"]:
        raise ValueError("Reconstructed market minutes differ from the registered feed")
    native_io.run_market_activity(ctx, "certify-roll-ledger")
    return [
        "market/engine_r216/ready.json",
        "market/engine_r216/cutoff_ready.json",
        "market/engine_r216/roll_parity.json",
        "market/input_files.json",
        "market/engine_r216/chain.csv",
        "market/engine_r216/bridges.csv",
        *ctx.files("market/engine_r216/paired/*.parquet"),
    ]


def certify_roll_ledger(study, bitcoin):
    """Record independent named-chain and bridge parity without requiring licensed oracle CSVs."""
    import hashlib
    import pandas as pd
    from btc_mbt.utils.artifacts import write_json
    from btc_mbt.workflows.market.utils.registered_coverage import ROLL_LEDGER_SHA256

    released = study / "market/engine_r216"
    results = {}
    for name, expected_digest in ROLL_LEDGER_SHA256.items():
        actual = pd.read_csv(released / name)
        # CSV newline differences between Windows and POSIX are not market differences.
        content = actual.to_csv(index=False, lineterminator="\n").encode("utf8")
        digest = hashlib.sha256(content).hexdigest()
        results[name] = {
            "rows": len(actual),
            "sha256": digest,
            "matched": digest == expected_digest,
        }
    write_json(released / "roll_parity.json", results)
