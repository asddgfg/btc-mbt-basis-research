"""Shared storage and dispatch for isolated numerical market activities."""


def run_market_activity(ctx, operation):
    """Spawn only the requested numerical activity using this run's native dependencies."""
    script = ctx.workflow_worker("market/worker.py")
    ctx.native(script, operation, ctx.study, ctx.bitcoin)


def _parquet(frame, dest, *, index=True):
    """Publish a complete parquet before callers certify its contents."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".partial")
    frame.to_parquet(pending, index=index, compression="zstd")
    pending.replace(dest)


def _books(study, *, with_sessions=False):
    """Rehydrate only the cleaned contract bars and, if requested, canonical CME dates."""
    import pandas as pd

    market = study / "market"
    books = {}
    for p in sorted((market / "clean/futures").glob("*.parquet")):
        frame = pd.read_parquet(p)
        if with_sessions:
            dates = pd.read_parquet(market / "calendar/sessions" / p.name)
            if not frame.index.equals(dates.index):
                raise ValueError(f"Clearing date index differs from trades: {p.stem}")
            frame["session_end_date"] = dates["session_end_date"]
        books[p.stem] = frame
    return books
