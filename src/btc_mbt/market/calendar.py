"""Reconstruct clearing sessions, reopening boundaries and trading halts."""

import pandas as pd

ONE = pd.Timedelta(minutes=1)


def inferred_pre24_sessions(timestamps):
    """Assign pre-migration trade dates in Chicago time, advancing the date at the
    evening reopen.
    """
    ct = timestamps.tz_convert("America/Chicago")
    days = ct.tz_localize(None).normalize() + pd.to_timedelta((ct.hour >= 17).astype(int), unit="D")
    return pd.Series(days.strftime("%Y-%m-%d"), timestamps)


def published_crypto_maintenance(timestamps):
    """CME Globex 24/7 weekday and Saturday blackouts, starting at the May 29 migration."""
    ct = timestamps.tz_convert("America/Chicago")
    minute = ct.hour * 60 + ct.minute
    weekday = (ct.dayofweek < 5) & (minute >= 16 * 60) & (minute < 16 * 60 + 2)
    saturday = (ct.dayofweek == 5) & (minute >= 2 * 60) & (minute < 4 * 60)
    after_migration = timestamps >= pd.Timestamp("2026-05-29 21:00", tz="UTC")
    return after_migration & (weekday | saturday)


def calendar_minutes(bars, events):
    """Build a UTC minute grid and exclusive session ends from CME events and trades.

    Fill unlabelled session dates in the supplied contract frames in place.
    Suppress scheduled maintenance minutes even when spot BTC keeps trading.
    """
    # Originally the source first maps the observed exchange session to a trading date.
    minimum = min(r.index.min() for r in bars.values())
    maximum = max(r.index.max() for r in bars.values())
    # Midnight can itself be the final observed bar in a partial download.
    grid = pd.date_range(
        minimum.floor("D"), (maximum + ONE).ceil("D"), inclusive="left", freq="min"
    )
    m = pd.concat([r.session_end_date.dropna() for r in bars.values()]).rename("session_end_date")
    if (m.groupby(level=0).nunique() > 1).any():
        raise ValueError("Conflicting CME session dates at the same instant")
    obs = m[~m.index.duplicated()].sort_index()
    date = pd.Series(pd.NaT, grid, dtype="datetime64[ns]")
    opened = pd.Series(False, grid)
    end = {}
    schedule = pd.DataFrame(events)
    if len(schedule) and "product_name" in schedule:
        schedule = schedule[
            schedule.product_name.str.fullmatch("Micro Bitcoin Futures", case=False, na=False)
        ]
    for value, g in schedule.groupby("session_end_date") if len(schedule) else []:
        active = None
        for row in g.sort_values("timestamp").itertuples():
            stamp = pd.Timestamp(row.timestamp).tz_convert("UTC")
            state = row.event.lower()
            if active is not None and state != "open":
                b = date.loc[active : stamp - ONE].index
                date.loc[b] = pd.Timestamp(value)
                opened.loc[b] = True
                end[pd.Timestamp(value)] = stamp
                active = None
            if state in ("open", "resume", "reopen") and active is None:
                active = stamp
    # Prior to the timestamped schedules endpoint's historical start, the clearing date
    # still comes on the individual trade records. Use the published, pre-24/7 Globex
    # hours intersected with observed session limits. A trade beyond either is retained.
    tagged = []
    for sym, r in bars.items():
        idx = r.index[r.session_end_date.isna()]
        if len(idx):
            prior = idx[idx < pd.Timestamp("2026-05-29 21:00", tz="UTC")]
            provisional = inferred_pre24_sessions(prior)
            assigned = date.reindex(idx).dt.strftime("%Y-%m-%d").combine_first(provisional)
            inferred = obs.reindex(idx).combine_first(assigned)
            r.loc[idx, "session_end_date"] = inferred
            if r.session_end_date.isna().any():
                missing = r.session_end_date.isna()
                raise ValueError(f"Missing clearing session for {sym} at {r.index[missing][0]}")
        tagged.append(r.session_end_date)
    observations = pd.concat(tagged)
    if (observations.groupby(level=0).nunique() > 1).any():
        raise ValueError("Conflicting sourced and derived CME session dates")
    obs = observations[~observations.index.duplicated()].sort_index()
    for value, group in obs.groupby(obs):
        day = pd.Timestamp(value)
        if day not in end:
            idx = date.loc[group.index.min() : group.index.max()].index
            local = idx.tz_convert("America/Chicago")
            active = ((local.dayofweek < 5) & (local.hour < 16)) | (
                ((local.dayofweek < 4) | (local.dayofweek == 6)) & (local.hour >= 17)
            )
            if day >= pd.Timestamp("2026-06-01"):
                # Without a verified revised-hours schedule, keep only minutes evidenced
                # by some real trade. This preserves trades without fabricating open hours.
                idx = group.index
            else:
                idx = idx[active]
            date.loc[idx] = day
            opened.loc[idx] = True
            normal_close = pd.Timestamp(value + " 16:00", tz="America/Chicago").tz_convert("UTC")
            end[day] = normal_close
        existing = date.loc[group.index]
        if (existing.notna() & existing.ne(day)).any():
            raise ValueError(f"Trade timestamps conflict with session schedule on {value}")
        date.loc[group.index] = day
        opened.loc[group.index] = True
    # Missing close events can make the preceding open last until pre_open. On Labor
    # Day 2026 this incorrectly registers 16:00 CT. Fail on contradictory real trades.
    # https://www.cmegroup.com/articles/faqs/frequently-asked-questions-cryptocurrency-futures.html
    blackout = published_crypto_maintenance(grid)
    conflicting = obs.index.intersection(grid[blackout])
    if len(conflicting):
        raise ValueError(
            f"Actual MBT prints during published maintenance: {conflicting[:5].tolist()}"
        )
    date.loc[blackout] = pd.NaT
    opened.loc[blackout] = False
    return pd.DataFrame(dict(session_end_date=date, trade_session=opened), index=grid), end
