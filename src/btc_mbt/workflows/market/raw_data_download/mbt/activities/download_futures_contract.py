"""Acquire a single mbt partition for the registered market study."""

from ...partition import publish_partition
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from ....utils.raw_inventory import START, STOP
from ....utils import registered_coverage
from ...http_client import cached_page
from ...candle_checks import certify_timestamps, valid_trade


MASSIVE = "https://api.massive.com/futures/v1/aggs/"


COLUMNS = [
    "contract",
    "ticker",
    "time",
    "session_end_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "transactions",
    "provider",
]


def clean_massive_url(url):
    """Allow only the documented HTTPS futures service and redact pagination credentials."""
    if not url:
        return None
    p = urlsplit(url)
    if (
        p.scheme != "https"
        or p.netloc != "api.massive.com"
        or not p.path.startswith("/futures/v1/aggs/")
    ):
        raise ValueError("Unexpected Massive pagination URL")
    query = [
        (k, v) for k, v in parse_qsl(p.query) if k.lower() not in {"apikey", "api_key", "token"}
    ]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(query), ""))


def download_massive(client, target, cache, record, supplement, expected):
    """Fetch the registered outright, merge licensed Databento gaps, and check the archived coverage."""
    import pandas as pd

    symbol, ticker = record["contract"], record["ticker"]
    first = max(
        pd.Timestamp(START, tz="UTC"),
        pd.Timestamp(record["first_trade_date"], tz="UTC") - pd.Timedelta(days=1),
    )
    end = min(
        pd.Timestamp(STOP, tz="UTC"),
        pd.Timestamp(record["last_trade_date"], tz="UTC") + pd.Timedelta(days=1),
    )
    params = {
        "resolution": "1min",
        "window_start.gte": first.value,
        "window_start.lt": end.value,
        "limit": 50000,
        "sort": "window_start.asc",
    }
    url = clean_massive_url(MASSIVE + ticker + "?" + urlencode(params)) if first < end else None

    def fetch_page(page_url):
        data = client.get(page_url, massive=True)
        if data.get("status") != "OK" or not isinstance(data.get("results", []), list):
            raise ValueError(f"Malformed Massive result for {symbol}")
        return {"results": data.get("results", []), "next": clean_massive_url(data.get("next_url"))}

    rows, seen_urls = [], set()
    previous = -1
    while url:
        if url in seen_urls:
            raise ValueError(f"Pagination cycle for {symbol}")
        seen_urls.add(url)
        page = cached_page(cache / symbol / f"{len(seen_urls):04d}.json.gz", url, fetch_page)
        for r in page["results"]:
            stamp = int(r["window_start"])
            values = [float(r[k]) for k in ("open", "high", "low", "close", "volume")]
            if (
                stamp % 60_000_000_000
                or stamp <= previous
                or not first.value <= stamp < end.value
                or r.get("ticker", ticker) != ticker
                or not valid_trade(*values)
                or not values[-1].is_integer()
            ):
                raise ValueError(f"Invalid Massive trade for {symbol} at {stamp}")
            previous = stamp
            if values[-1]:
                rows.append(
                    [
                        symbol,
                        ticker,
                        pd.Timestamp(stamp, tz="UTC"),
                        r.get("session_end_date"),
                        *values,
                        r.get("transactions"),
                        "Massive",
                    ]
                )
        url = clean_massive_url(page["next"])
    fresh = pd.DataFrame(rows, columns=COLUMNS)
    archive_rows = pd.DataFrame(columns=COLUMNS)
    if expected[2]:
        external = pd.read_csv(supplement)
        if not set(COLUMNS).issubset(external.columns) or not external.contract.eq(symbol).all():
            raise ValueError(f"Invalid licensed CME/Databento supplement for {symbol}")
        archive_rows = external.loc[
            external.provider.str.startswith("Databento", na=False), COLUMNS
        ].copy()
        archive_rows["time"] = pd.to_datetime(archive_rows.time, utc=True)
        if (
            len(archive_rows) != expected[2]
            or not archive_rows.ticker.eq(ticker).all()
            or archive_rows.time.duplicated().any()
            or archive_rows.time.isna().any()
            or not archive_rows.time.between(first, end, inclusive="left").all()
            or not archive_rows.time.dt.floor("min").eq(archive_rows.time).all()
            or not all(
                valid_trade(*entry) and float(entry[-1]).is_integer() and entry[-1] > 0
                for entry in archive_rows[["open", "high", "low", "close", "volume"]].itertuples(
                    index=False, name=None
                )
            )
        ):
            raise ValueError(f"Licensed supplement has invalid coverage or candles for {symbol}")
    gap = archive_rows.loc[~archive_rows.time.isin(fresh.time)]
    pieces = [frame for frame in (fresh, gap) if not frame.empty]
    combined = pd.concat(pieces, ignore_index=True).sort_values("time") if pieces else fresh.copy()
    if combined.time.duplicated().any():
        raise ValueError(f"Duplicate licensed supplement dates for {symbol}")
    coverage = certify_timestamps(combined.time, expected, symbol)
    if not combined.empty:
        combined["time"] = pd.to_datetime(combined.time, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    combined.to_csv(target, index=False, compression="gzip")
    return {
        "massive_trade_minutes": len(fresh),
        "licensed_databento_gap_minutes": len(gap),
        **coverage,
    }


def download_futures_contract(ctx, name):
    """Acquire one named CME outright, including its separately licensed gap rows."""
    symbol = name.name.removesuffix(".csv.gz")

    def fetch(target):
        """Fetch the exchange trade bars and reconcile the registered Databento supplement."""
        data = download_massive(
            ctx.client,
            target,
            ctx.output / ".pages/massive",
            ctx.contracts[symbol],
            ctx.supplement / name.name,
            registered_coverage.MBT_COVERAGE[symbol],
        )
        return {**data, "origin": "Massive HTTP plus separately licensed Databento gap rows"}

    return publish_partition(ctx, name, fetch)
