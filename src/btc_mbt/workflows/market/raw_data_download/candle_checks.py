"""Validate trade candles and report coverage relative to the frozen feed."""

import math
import hashlib


def valid_trade(op, high, low, close, volume):
    """Reject impossible prices and non-finite candles before they can enter a market tape."""
    return (
        all(math.isfinite(x) for x in (op, high, low, close, volume))
        and 0 < low <= min(op, close) <= max(op, close) <= high
        and volume >= 0
    )


def certify_timestamps(timestamps, expected, partition):
    """Compare the fresh trade-minute calendar with the release fingerprint, without old candles."""
    import pandas as pd

    ticks = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).sort_values()
    values = ticks.to_numpy(dtype="datetime64[ns]").astype("<i8")
    digest = hashlib.sha256(values.tobytes()).hexdigest()
    expected_count, expected_digest = expected[:2]
    if len(ticks) < expected_count:
        raise ValueError(
            f"{partition}: provider trade-minute coverage changed from the registered release "
            f"(expected {expected_count}, observed {len(ticks)}). Verify entitlements and gap exports."
        )
    return {
        "expected_trade_minutes": expected_count,
        "trade_minute_sha256": digest,
        "matched_registered_trade_minutes": len(ticks) == expected_count
        and digest == expected_digest,
    }
