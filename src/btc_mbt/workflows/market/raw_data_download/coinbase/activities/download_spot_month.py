"""Acquire a single coinbase partition for the registered market study."""

from ...partition import publish_partition
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from ...http_client import cached_page
from ...candle_checks import certify_timestamps, valid_trade
from ....utils import registered_coverage


COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


MINUTE = timedelta(minutes=1)


def download_coinbase(client, target, cache, lo, hi, expected):
    """Download one BTC-USD UTC month in at most 300-candle requests, preserving missing minutes."""
    import pandas as pd

    start = datetime.combine(lo, datetime.min.time(), timezone.utc)
    stop = datetime.combine(hi, datetime.min.time(), timezone.utc)
    records = {}
    while start < stop:
        end = min(start + 300 * MINUTE, stop)
        url = (
            COINBASE
            + "?"
            + urlencode(
                {"start": start.isoformat(), "end": (end - MINUTE).isoformat(), "granularity": 60}
            )
        )
        page = cached_page(cache / (start.strftime("%Y%m%dT%H%M") + ".json.gz"), url, client.get)
        if not isinstance(page, list):
            raise ValueError("Malformed Coinbase response; expected a candle array")
        for stamp, low, high, op, close, volume in page:
            if not start.timestamp() <= stamp < end.timestamp():
                continue  # Coinbase may return records preceding the request.
            if stamp % 60 or not valid_trade(op, high, low, close, volume):
                raise ValueError(f"Invalid Coinbase trade at {stamp}")
            if volume == 0:
                continue
            row = (op, high, low, close, volume)
            if stamp in records and records[stamp] != row:
                raise ValueError(f"Conflicting Coinbase candle at {stamp}")
            records[stamp] = row
        start = end
    frame = pd.DataFrame.from_dict(
        records, orient="index", columns=["open", "high", "low", "close", "volume"]
    )
    if frame.empty:
        raise ValueError(f"No Coinbase trades in {lo:%Y-%m}")
    frame.index = pd.to_datetime(frame.index, unit="s", utc=True)
    coverage = certify_timestamps(frame.index, expected, f"BTC-USD_{lo:%Y-%m}")
    frame.sort_index().rename_axis("time").reset_index().to_parquet(target, index=False)
    return {"coinbase_trade_minutes": len(frame), **coverage}


def download_spot_month(ctx, name):
    """Acquire one registered UTC month of Coinbase BTC-USD trades."""
    month = name.stem.removeprefix("BTC-USD_")
    lo, hi = ctx.windows[month]

    def fetch(target):
        """Download and validate candles before the shared publisher commits the partition."""
        data = download_coinbase(
            ctx.client,
            target,
            ctx.output / ".pages/coinbase",
            lo,
            hi,
            registered_coverage.SPOT_COVERAGE[month],
        )
        return {**data, "origin": "Coinbase Exchange HTTP"}

    return publish_partition(ctx, name, fetch)
