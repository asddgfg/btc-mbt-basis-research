"""Exercise reference diagnostics without requiring licensed files or a fitting backend."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from btc_mbt.workflows import prerequisites


class NativePrerequisitesTests(unittest.TestCase):
    """Confirm missing reference inputs fail before launching any expensive subprocess."""

    def test_windows_platform_check_precedes_external_tree_access(self):
        """A cross-platform install can import the package, then opt into a Windows-only run."""
        with patch.object(prerequisites.sys, "platform", "linux"):
            with patch.object(prerequisites, "_reference_errors") as check:
                with self.assertRaisesRegex(ValueError, "requires Windows"):
                    prerequisites.check_native_environment()
                check.assert_not_called()

    def test_missing_original_sources_name_both_trees_and_omit_import_probe(self):
        """An actionable report identifies missing original models and the registry."""
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with (
                patch.object(prerequisites.sys, "platform", "win32"),
                patch.dict(
                    prerequisites.os.environ,
                    {
                        "BTC_MBT_REFERENCE_ROOT": str(home / "codes"),
                        "BTC_MBT_MODEL_ROOT": str(home / "models"),
                        "BTC_MBT_DEPS": "",
                    },
                ),
                patch.object(prerequisites, "_probe_libraries") as probe,
            ):
                with self.assertRaises(ValueError) as error:
                    prerequisites.check_native_environment()
                self.assertIn(str(home / "codes/config.active.json"), str(error.exception))
                self.assertIn(
                    str(home / "models/paper06_kalmannet/gain_net.py"), str(error.exception)
                )
                probe.assert_not_called()

    def test_registry_diagnostics_follow_the_registered_component_path(self):
        """A present registry must point at its actual protocol and deployment tree."""
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            components = home / "other-study/sequential"
            (home / "config.active.json").write_text(json.dumps({"research_root": str(components)}))
            errors = prerequisites._reference_errors(home, home / "models")
            self.assertIn(f"Missing reference file: {components / 'config.json'}", errors)
            self.assertIn(
                f"Missing reference file: {components.parent / 'by_deployment_20261117/runtime.py'}",
                errors,
            )

    def test_native_import_errors_reach_the_caller(self):
        """A missing compiled module is diagnosed without attributing it to market data."""
        with (
            patch.object(prerequisites.sys, "platform", "win32"),
            patch.object(prerequisites, "_reference_errors", return_value=[]),
            patch.dict(
                prerequisites.os.environ,
                {
                    "BTC_MBT_REFERENCE_ROOT": ".",
                    "BTC_MBT_MODEL_ROOT": ".",
                    "BTC_MBT_DEPS": "",
                },
            ),
            patch.object(
                prerequisites, "_probe_libraries", return_value=["gain_net: missing jaxlib"]
            ),
        ):
            with self.assertRaisesRegex(ValueError, "missing jaxlib"):
                prerequisites.check_native_environment()

    def test_missing_model_location_points_to_configuration(self):
        """A fresh checkout can diagnose a private configuration without knowing its owner's paths."""
        with (
            patch.object(prerequisites.sys, "platform", "win32"),
            patch.dict(prerequisites.os.environ, {"BTC_MBT_MODEL_ROOT": ""}),
            self.assertRaisesRegex(ValueError, "BTC_MBT_MODEL_ROOT"),
        ):
            prerequisites.check_native_environment()
