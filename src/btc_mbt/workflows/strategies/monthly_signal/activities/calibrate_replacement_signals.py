"""Apply all four upper-side candidate families to their common 27-model grid."""

from btc_mbt.workflows.strategies.candidates import UPPER_FAMILIES


def replacement_signals(ctx, month):
    """Apply all four upper-side candidate families to their common 27-model grid."""
    # The account preparation enables a shared in-process grid. Splitting the four
    # families into separate processes would reconstruct it four times per month.
    outputs = [
        f"long/work/btc_reselect_2025/{family}/{month}.{extension}"
        for family in UPPER_FAMILIES
        for extension in ("parquet", "csv")
    ]
    # Upper-side workers atomically publish the CSV after writing the Parquet.
    # Invalidate a stray completion marker so the native retry rebuilds the pair.
    for parquet, csv in zip(outputs[::2], outputs[1::2], strict=True):
        if not ctx.artifact(parquet).is_file():
            ctx.artifact(csv).unlink(missing_ok=True)
    ctx.worker("long/rerun.py", "month", "--stage", "core", "--month", month)
    return outputs
