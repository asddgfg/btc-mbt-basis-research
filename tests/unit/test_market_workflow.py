"""Exercise offline and cold-network acquisition, restart checkpoints and provider coverage."""

import csv
import gzip
import hashlib
import json
import os
from datetime import date
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase, mock, skipUnless
from importlib.util import find_spec
from urllib.parse import parse_qs, urlsplit

from btc_mbt.workflows.market.raw_data_download import execution as download_execution
from btc_mbt.workflows.market.raw_data_download import http_client
from btc_mbt.workflows.market.raw_data_download.mbt.activities import download_futures_contract
from btc_mbt.workflows.market.utils import raw_inventory, registered_coverage
from btc_mbt.workflows.market.raw_data_download.execution import (
    acquire_raw_data,
    archive_download_plan,
)
from btc_mbt.workflows.market.utils.raw_inventory import verify_raw_bundle


def contract(symbol, ticker):
    """Build a dated CME catalog record suitable for the named-contract validator."""
    return {
        "contract": symbol,
        "ticker": ticker,
        "first_trade_date": "2024-11-01",
        "last_trade_date": "2024-12-27",
        "product_code": "MBT",
        "trading_venue": "XCME",
    }


def digest(stamps):
    """Use canonical UTC nanoseconds, encoded as signed little-endian 64-bit integers."""
    return hashlib.sha256(b"".join(struct.pack("<q", v) for v in sorted(stamps))).hexdigest()


class MarketAcquisitionTests(TestCase):
    """Check acquisition independently of the private research workers and live HTTP services."""

    def setUp(self):
        """Create a fixture whose historical spot month and named futures never exist by default."""
        context = TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.base = self.root / "workspace" / raw_inventory.BTC
        self.combined = self.base / "combined"
        self.combined.mkdir(parents=True)
        self.records = [contract("MBTZ24", "MBTZ4"), contract("MBTF25", "MBTF5")]
        (self.combined / "contracts.json").write_text(json.dumps({"contracts": self.records}))
        (self.combined / "schedules.json").write_text('{"results":[]}')
        self.enterContext(
            mock.patch.object(
                raw_inventory,
                "REFERENCE_SHA256",
                {
                    "combined/" + name: hashlib.sha256(
                        (self.combined / name).read_bytes()
                    ).hexdigest()
                    for name in ("schedules.json", "contracts.json")
                },
            )
        )

        def windows():
            """Use a single UTC day to exercise the real Coinbase 300-candle pagination."""
            yield date(2024, 11, 23), date(2024, 11, 24)

        for module in (raw_inventory, download_execution):
            self.enterContext(mock.patch.object(module, "months", windows))

    def test_archive_plan_resume_and_changed_partition(self):
        """Require the whole partition list, reuse a sealed bundle, and reject file edits."""
        (self.combined / "coverage.json").write_text('{"complete":true}')
        names = raw_inventory.expected_partitions(self.base)
        for name in (*names["coinbase"], *names["mbt"]):
            path = self.base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"archived OHLCV")
        workspace, bundle = self.root / "workspace", self.root / "raw"
        plan = archive_download_plan(workspace)
        self.assertIn("coinbase_btc_usd_2024_11_parquet", plan)
        self.assertIn("combined_bars_mbtz24_csv_gz", plan)
        manifest = acquire_raw_data(workspace, bundle)
        self.assertEqual(len(verify_raw_bundle(bundle)), 6)
        self.assertEqual(acquire_raw_data(workspace, bundle), manifest)
        (bundle / names["coinbase"][0]).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed or invalid raw partition"):
            acquire_raw_data(workspace, bundle)

    @skipUnless(
        find_spec("pandas") and find_spec("pyarrow"),
        "HTTP candle integration needs pandas and pyarrow",
    )
    def test_network_restarts_without_any_registered_trade_file(self):
        """Use mocked, paginated endpoints plus an external single-contract licensed gap export."""
        base_stamp = 1732320000  # 2024-11-23T00:00:00Z
        one = base_stamp * 1_000_000_000
        gap = one + 60_000_000_000
        self.enterContext(
            mock.patch.object(registered_coverage, "SPOT_COVERAGE", {"2024-11": (1, digest([one]))})
        )
        self.enterContext(
            mock.patch.object(
                registered_coverage,
                "MBT_COVERAGE",
                {"MBTZ24": (2, digest([one, gap]), 1), "MBTF25": (1, digest([one]), 0)},
            )
        )
        self.enterContext(mock.patch.dict(os.environ, {"MASSIVE_API_KEY": "dummy-fixture"}))
        supplement = self.root / "licensed"
        (supplement / "bars").mkdir(parents=True)
        with gzip.open(supplement / "bars/MBTZ24.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(download_futures_contract.COLUMNS)
            writer.writerow(
                [
                    "MBTZ24",
                    "MBTZ4",
                    "2024-11-23T00:01:00Z",
                    "2024-11-25",
                    90,
                    91,
                    89,
                    90,
                    1,
                    1,
                    "Databento",
                ]
            )
        calls = {"spot": 0, "fail_once": True}

        def response(client, url, *, massive=False):
            """Return the two providers' native candle schemas without real network access."""
            if not massive:
                calls["spot"] += 1
                query = parse_qs(urlsplit(url).query)
                return (
                    [[base_stamp, 89, 91, 90, 90, 1]]
                    if query["start"][0].startswith("2024-11-23T00:00")
                    else []
                )
            if calls["fail_once"]:
                calls["fail_once"] = False
                raise RuntimeError("fixture interruption")
            return {
                "status": "OK",
                "results": [
                    {
                        "window_start": one,
                        "open": 90,
                        "high": 91,
                        "low": 89,
                        "close": 90,
                        "volume": 1,
                        "transactions": 1,
                        "session_end_date": "2024-11-25",
                    }
                ],
            }

        workspace, out = self.root / "workspace", self.root / "network"
        self.enterContext(mock.patch.object(http_client.ProviderClient, "get", response))
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            acquire_raw_data(workspace, out, source="network", databento_dir=supplement)
        requests = calls["spot"]
        manifest = acquire_raw_data(workspace, out, source="network", databento_dir=supplement)
        self.assertEqual(calls["spot"], requests)
        self.assertEqual(len(verify_raw_bundle(out)), 6)
        self.assertFalse((self.base / "coinbase").exists())
        self.assertFalse((self.combined / "bars").exists())
        proven = json.loads(manifest.read_text(encoding="utf-8-sig"))["provenance"]
        self.assertEqual(proven["combined/bars/MBTZ24.csv.gz"]["licensed_databento_gap_minutes"], 1)

    def test_paginated_provider_never_forwards_an_authenticated_foreign_url(self):
        """Keep Massive pagination on the documented host and remove the provider key from caches."""
        path = "https://api.massive.com/futures/v1/aggs/MBTZ4?cursor=abc&apiKey=example"
        self.assertEqual(download_futures_contract.clean_massive_url(path), path.split("&")[0])
        with self.assertRaises(ValueError):
            download_futures_contract.clean_massive_url(
                path.replace("api.massive.com", "example.org")
            )

    @skipUnless(
        find_spec("pandas") and find_spec("pyarrow"), "Native pairing needs pandas and pyarrow"
    )
    def test_split_clean_calendar_roll_pair_reproduces_native_market(self):
        """Round-trip the workflow boundaries and compare outputs with the market CLI entry point."""
        import pandas as pd
        from btc_mbt.market.tape import make_market
        from btc_mbt.workflows.market.worker import OPERATIONS

        (self.combined / "coverage.json").write_text('{"complete":true}')
        bars = self.combined / "bars"
        bars.mkdir()
        times = pd.to_datetime(
            ["2024-11-25T18:00Z", "2024-11-25T18:02Z", "2024-11-25T21:59Z", "2024-11-26T18:00Z"],
            utc=True,
        )
        spot = pd.DataFrame(
            {
                "time": times,
                "open": 90,
                "high": 92,
                "low": 89,
                "close": [91, 90, 91, 90],
                "volume": 1,
            }
        )
        (self.base / "coinbase").mkdir()
        spot.to_parquet(self.base / "coinbase/BTC-USD_2024-11.parquet", index=False)
        for i, record in enumerate(self.records):
            rows = spot.copy()
            rows["ticker"], rows["contract"] = record["ticker"], record["contract"]
            rows["session_end_date"] = [day.date().isoformat() for day in times]
            rows["transactions"], rows["provider"], rows["volume"] = 1, "Massive", 1 + i
            rows.to_csv(bars / (record["contract"] + ".csv.gz"), index=False, compression="gzip")
        old, study = self.root / "old", self.root / "new"
        make_market(
            self.combined,
            self.base / "coinbase",
            old,
            stop="2026-11-21",
            coverage_audit=lambda base, dest: pd.DataFrame({"missing_all_eligible_minutes": [0]}),
        )
        for fn in (
            OPERATIONS["clean-spot"],
            OPERATIONS["clean-futures"],
            OPERATIONS["calendar"],
            OPERATIONS["roll-chain"],
            OPERATIONS["pair"],
        ):
            fn(study, self.base)
        rebuilt = study / "market/paired_build"
        for name in ("chain.csv", "bridges.csv"):
            self.assertEqual((rebuilt / name).read_bytes(), (old / name).read_bytes())
        pd.testing.assert_frame_equal(
            pd.read_parquet(rebuilt / "paired/2024-11.parquet"),
            pd.read_parquet(old / "paired/2024-11.parquet"),
            check_exact=True,
        )
