"""Select the front contract using information available at the previous close."""

import numpy as np
import pandas as pd

from .calendar import ONE


def contract_chain(meta, bars, clock, session_ends):
    """Choose the front chain using the preceding clearing session's volume.

    Return the daily contract map and a roll ledger. Apply a signal offset
    only when both legs printed at the same prior close. A missing bridge
    starts a new segment so historical spreads never span an unpriced jump.
    """
    agg = {s: r.volume.groupby(r.session_end_date).sum() for s, r in bars.items()}
    days = sorted(clock.session_end_date.dropna().unique())
    prev, yesterday, offset, segment = None, None, 0.0, 1
    records, changes = [], []
    for day in map(pd.Timestamp, days):
        key = str(day.date())
        pool = meta[(meta.first_trade_date <= key) & (meta.last_trade_date > key)]
        pool = pool.sort_values("last_trade_date").index[:2].tolist()
        if not pool:
            raise ValueError(f"No listed nonexpiring MBT contract on {key}")
        # Today's total is unknown when the contract for today is selected.
        volumes = {
            s: agg[s].get(yesterday.date().isoformat(), np.nan)
            for s in pool
            if s in agg and yesterday is not None
        }
        observed = [s for s in pool if pd.notna(volumes.get(s))]
        current = (
            max(observed, key=volumes.get) if observed else (prev if prev in pool else pool[0])
        )
        if prev is not None and prev != current:
            anchor = session_ends[yesterday] - ONE
            prices = [
                bars[s].close.get(anchor, np.nan) if s in bars else np.nan for s in (prev, current)
            ]
            linked = bool(np.isfinite(prices).all())
            if linked:
                offset += prices[0] - prices[1]
            else:
                offset, segment = 0.0, segment + 1
            changes.append(
                dict(
                    session=day,
                    old=prev,
                    new=current,
                    anchor=anchor,
                    linked=linked,
                    old_close=prices[0],
                    new_close=prices[1],
                    usd_offset=offset,
                )
            )
        expiry_day = meta.loc[current, "last_trade_date"]
        expiry = pd.Timestamp(expiry_day + " 16:00", tz="Europe/London").tz_convert("UTC")
        records.append(
            dict(
                session_end_date=day,
                contract=current,
                signal_segment_id=segment,
                signal_offset=offset,
                expiry=expiry,
                prior_session=yesterday,
                prior_selected_volume=volumes.get(current, np.nan),
            )
        )
        yesterday, prev = day, current
    return pd.DataFrame(records).set_index("session_end_date"), pd.DataFrame(changes)
