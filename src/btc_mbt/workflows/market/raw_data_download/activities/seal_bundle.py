"""Seal all verified provider partitions as one raw data bundle."""

from btc_mbt.utils.artifacts import sha256_file, write_json
from ...utils.raw_inventory import MANIFEST, SCHEMA, START, STOP, verify_raw_bundle


def seal_bundle(ctx):
    """Seal verified output digests and provider provenance only after all partitions succeeded."""
    if ctx.source == "network":
        counts = [r for r in ctx.observations.values() if "massive_trade_minutes" in r]
        massive = sum(r["massive_trade_minutes"] for r in counts)
        gaps = sum(r["licensed_databento_gap_minutes"] for r in counts)
        coverage = "combined/coverage.json"
        write_json(
            ctx.output / coverage,
            {
                "complete": True,
                "retrieval_complete": True,
                "massive_rows": massive,
                "licensed_databento_rows": gaps,
                "merged_rows": massive + gaps,
                "source": "Massive HTTP with dated licensed Databento supplement",
            },
        )
        ctx.completed[coverage] = sha256_file(ctx.output / coverage)
    write_json(
        ctx.output / MANIFEST,
        {
            "schema": SCHEMA,
            "start": START.isoformat(),
            "stop_exclusive": STOP.isoformat(),
            "source": ctx.source,
            "files": dict(sorted(ctx.completed.items())),
            "provenance": ctx.observations,
        },
    )
    verify_raw_bundle(ctx.output)
    return [MANIFEST]
