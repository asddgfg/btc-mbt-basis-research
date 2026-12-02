"""Exercise the Windows batch labels through cmd.exe, including on an extracted checkout."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class WindowsLauncherTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows batch launcher")
    def test_task_status_dispatches_without_starting_a_replay(self):
        """The status label must survive checkout line endings and paths containing spaces."""
        project = Path(__file__).resolve().parents[2]
        launcher = project / "run_local.cmd"
        if not launcher.exists():
            self.skipTest("The public portable package uses the Python CLI")
        with TemporaryDirectory(prefix="btc study ") as raw:
            workspace = Path(raw)
            catalog = workspace / "work/btc_mbt_2025_2026/combined/contracts.json"
            catalog.parent.mkdir(parents=True)
            catalog.write_text("{}")
            result = subprocess.run(
                ["cmd.exe", "/d", "/c", "run_local.cmd", "status", "--tasks"],
                cwd=project,
                env={**os.environ, "BTC_MBT_PYTHON": sys.executable, "BTC_MBT_WORKSPACE": raw},
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            states = json.loads(result.stdout[result.stdout.index("{") :])
            self.assertEqual(set(states.values()), {"pending"})
            self.assertFalse((workspace / "outputs/btc_run").exists())
