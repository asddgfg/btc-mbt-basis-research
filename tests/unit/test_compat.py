"""Verify native source restoration, user edits and safe failure during extraction."""

import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from zipfile import ZipFile

from btc_mbt.compat import materialize_sources


class RuntimeLayoutTests(unittest.TestCase):
    """Use a tiny source snapshot instead of mounting any exchange data."""

    def setUp(self):
        """Create a one-module legacy archive and a canonical replacement implementation."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, {"BTC_MBT_LEGACY_ARCHIVE": ""}))
        self.home = Path(tmp.name)
        self.project = self.home / "checkout"
        research = self.project / "research"
        research.mkdir(parents=True)
        archive = self.project / "source.zip"
        key = "work/prices.py"
        with ZipFile(archive, "w") as z:
            z.writestr(key, b"old")
            z.writestr("file_sha256.json", json.dumps({key: hashlib.sha256(b"old").hexdigest()}))
        (research / "prices.py").write_text("new", encoding="utf-8")
        self.index = {
            "archive": "source.zip",
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "sources": {key: "research/prices.py"},
        }
        self.inventory = research / "runtime_map.json"
        self.inventory.write_text(json.dumps(self.index), encoding="utf-8")

    def test_editable_source_wins_and_existing_run_is_protected(self):
        """An older program in the snapshot must not shadow its active successor."""
        target = self.home / "runtime"
        self.assertEqual(materialize_sources(self.project, target), target)
        self.assertEqual((target / "work/prices.py").read_text(), "new")
        with self.assertRaises(FileExistsError):
            materialize_sources(self.project, target)

    def test_broken_archive_never_publishes_a_partial_runtime(self):
        """Wrong hashes fail before a consumer can see an incomplete directory."""
        self.index["archive_sha256"] = "x" * 64
        self.inventory.write_text(json.dumps(self.index), encoding="utf-8")
        target = self.home / "runtime"
        with self.assertRaises(ValueError):
            materialize_sources(self.project, target)
        self.assertFalse(target.exists())

    def test_private_snapshot_can_live_outside_checkout(self):
        """A wheel or Git checkout works with the registered ZIP on a separate local volume."""
        archive = self.home / "private-native.zip"
        (self.project / self.index.pop("archive")).replace(archive)
        self.inventory.write_text(json.dumps(self.index), encoding="utf-8")
        with patch.dict(os.environ, {"BTC_MBT_LEGACY_ARCHIVE": str(archive)}):
            target = materialize_sources(self.project, self.home / "runtime")
        self.assertEqual((target / "work/prices.py").read_text(), "new")

    def test_public_checkout_explains_missing_native_snapshot(self):
        """An unavailable optional snapshot cannot silently start a different historical engine."""
        self.index.pop("archive")
        self.inventory.write_text(json.dumps(self.index), encoding="utf-8")
        with self.assertRaisesRegex(FileNotFoundError, "BTC_MBT_LEGACY_ARCHIVE"):
            materialize_sources(self.project, self.home / "runtime")
