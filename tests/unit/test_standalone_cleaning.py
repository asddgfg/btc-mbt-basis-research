"""Check that cleaning is reusable on its own, including a partial run and resume."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from btc_mbt.workflows.market.standalone_cleaning.execution import clean_raw_data


class StandaloneCleaningTests(unittest.TestCase):
    def test_partial_cleaning_resumes_without_model_or_ledger_inputs(self):
        """Use a bundle with no research workspace; the committed spot leg runs just once."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw, output = root / "raw", root / "clean"
            raw.mkdir()
            manifest = raw / "raw_data_manifest.json"
            manifest.write_text("registered feed fixture")
            calls = []

            def write_partition(ctx, operation):
                """Represent the two expensive native transforms with one file each."""
                self.assertEqual(ctx.bitcoin, raw)
                calls.append(operation)
                name = {
                    "clean-spot": "spot/BTC-USD_2025-01.parquet",
                    "clean-futures": "futures/MBTF25.parquet",
                }[operation]
                artifact = ctx.study / "market/clean" / name
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(operation.encode("ascii"))

            with (
                patch("btc_mbt.workflows.market.standalone_cleaning.execution.verify_raw_bundle"),
                patch(
                    "btc_mbt.workflows.market.utils.native_io.run_market_activity",
                    write_partition,
                ),
            ):
                first = clean_raw_data(
                    raw, output, root, through="data_cleaning/normalize_coinbase_minutes"
                )
                self.assertTrue((first / "spot/BTC-USD_2025-01.parquet").is_file())
                clean_raw_data(raw, output, root)
                clean_raw_data(raw, output, root)
                self.assertEqual(calls, ["clean-spot", "clean-futures"])
                manifest.write_text("other feed")
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    clean_raw_data(raw, output, root)
