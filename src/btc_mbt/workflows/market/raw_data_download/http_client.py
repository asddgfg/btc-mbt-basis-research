"""Rate-limited, same-host HTTP requests and atomic provider-page caching."""

import gzip
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class SameHostRedirect(HTTPRedirectHandler):
    """Never send a provider authorization header to another host or downgrade TLS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target, previous = urlsplit(newurl), urlsplit(req.full_url)
        if target.scheme != "https" or target.netloc != previous.netloc:
            raise ValueError("Cross-host market-data redirect rejected")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ProviderClient:
    """A bounded read-only REST client; authenticated URLs and headers never enter receipts."""

    def __init__(self, massive_key):
        self.key = massive_key
        self.opener = build_opener(SameHostRedirect())
        self.last_request = {}

    def get(self, url, *, massive=False):
        """Retry transient read failures, respecting each provider's registered rate limit."""
        host = "api.massive.com" if massive else "api.exchange.coinbase.com"
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != host:
            raise ValueError("Invalid provider URL")
        headers = {"User-Agent": "btc-mbt-research/2.0"}
        if massive:
            if not self.key:
                raise ValueError(
                    "MASSIVE_API_KEY or POLYGON_API_KEY is required for network acquisition"
                )
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(6):
            wait = self.last_request.get(host, 0) + (12.4 if massive else 0.15) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last_request[host] = time.monotonic()
            try:
                with self.opener.open(Request(url, headers=headers), timeout=60) as stream:
                    return json.load(stream)
            except HTTPError as error:
                if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 5:
                    raise RuntimeError(
                        f"{host} returned HTTP {error.code}; verify data entitlement"
                    ) from None
                time.sleep(60 if error.code == 429 else 2**attempt)
            except (URLError, TimeoutError):
                if attempt == 5:
                    raise RuntimeError(f"{host} timed out after retries") from None
                time.sleep(2**attempt)


def cached_page(path, url, fetch):
    """Cache fully validated HTTP pages atomically so a retry need not repeat completed pages."""
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf8") as stream:
            saved = json.load(stream)
        if saved["url"] != url:
            raise ValueError(f"Market page request changed: {path.name}")
        return saved["page"]
    page = fetch(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf8") as stream:
        json.dump({"url": url, "page": page}, stream, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)
    return page
