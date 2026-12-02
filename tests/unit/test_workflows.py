"""Regression tests for temporal stage boundaries, private outputs and restart safety."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from btc_mbt.utils.artifacts import sha256_file, write_json
from btc_mbt.workflows import ReplayWorkflow, STAGES
from btc_mbt.workflows.inputs import stage_inputs
from btc_mbt.workflows.pipeline import source_fingerprint
from btc_mbt.workflows.strategies import POLICIES, verify_frozen
from btc_mbt.workflows.definition import Activity, Workflow, WorkflowGraph


class WorkflowTests(unittest.TestCase):
    """Exercise state transitions without model training, live APIs or licensed quotes."""

    def setUp(self):
        """Give each test a separate input area and output directory."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "source"
        self.workspace.mkdir()
        self.pipeline = ReplayWorkflow(self.workspace, self.root / "run")
        self.enterContext(patch.dict(os.environ, {"BTC_MBT_LEGACY_ARCHIVE": ""}))

    def test_plan_is_read_only_and_chronological(self):
        """Inspecting the workflow should not stage data or mutate the checkout."""
        self.assertEqual(
            self.pipeline.plan(), ("market", "fit", "select", "freeze", "replay", "reconcile")
        )
        self.assertEqual(self.pipeline.status(), dict.fromkeys(STAGES, "pending"))
        self.assertFalse(self.pipeline.ctx.directory.exists())

    def test_does_not_adopt_foreign_work(self):
        """A run cannot overwrite existing photos, ledgers or older published results."""
        self.pipeline.ctx.directory.mkdir()
        foreign = self.pipeline.ctx.directory / "result.csv"
        foreign.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.pipeline.run("market")
        self.assertEqual(foreign.read_text(), "keep")
        self.assertFalse((self.pipeline.ctx.directory / "run.json").exists())

    def test_selection_never_dispatches_forward(self):
        """All ten deployment folds are selected explicitly before either forward account."""
        ids = self.pipeline.graph.through("select")
        self.assertTrue(any(p.startswith("select/") for p in ids))
        self.assertFalse(any(p.startswith(("freeze/", "replay/")) for p in ids))
        self.assertEqual({p[:7] for p in self.pipeline.graph.leaves("select")}, {"select/"})

    def test_frozen_decision_cannot_be_replaced(self):
        """Catch an altered selected policy even when the filename remains the same."""
        ctx = self.pipeline.ctx
        digests = {}
        for name, path in POLICIES.items():
            write_json(ctx.study / path, {"strategy": name})
            digests[name] = sha256_file(ctx.study / path)
        write_json(ctx.study / "frozen_policies.json", digests)
        self.assertEqual(verify_frozen(ctx), digests)
        write_json(ctx.study / POLICIES["arbitrage"], {"strategy": "changed"})
        with self.assertRaisesRegex(ValueError, "Frozen arbitrage"):
            verify_frozen(ctx)

    def test_failed_stage_has_no_receipt_and_prior_stage_is_reused(self):
        """Simulate failure after market publication; retries validate the prior receipt."""
        calls = []

        def stage(ctx):
            """Write the only finished step's synthetic, checkable receipt."""
            calls.append("market")
            write_json(ctx.study / "prices.json", {"bars": 2})
            return ["prices.json"]

        def failed_fit(ctx):
            """Model a fitting error before the training receipt can be committed."""
            raise ValueError("fit failed")

        self.pipeline = ReplayWorkflow(
            self.workspace,
            self.root / "run",
            graph=WorkflowGraph(
                Workflow(
                    "research",
                    (
                        Workflow("market", (Activity("stage", stage),)),
                        Workflow("fit", (Activity("train", failed_fit),)),
                    ),
                )
            ),
        )
        with (
            patch("btc_mbt.workflows.prerequisites.check_native_environment"),
            patch.object(
                self.pipeline,
                "_prepare",
                lambda: write_json(self.pipeline.ctx.directory / "run.json", {"schema": 1}),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "fit failed"):
                self.pipeline.run("fit")
            self.assertFalse((self.pipeline.receipts / "fit.json").exists())
            self.assertEqual(self.pipeline.run("market")["market"], "complete")
            self.assertEqual(calls, ["market"])
            write_json(self.pipeline.ctx.study / "prices.json", {"bars": 3})
            with self.assertRaisesRegex(ValueError, "has changed"):
                self.pipeline.status()

    def test_input_files_do_not_overwrite_native_source(self):
        """Detect collisions before a data link or cross-volume copy can replace source."""
        relative = Path("market") / "price.csv"
        source = self.workspace / relative
        source.parent.mkdir()
        source.write_text("1.2")
        runtime = self.root / "private"
        stage_inputs(self.workspace, runtime, [relative])
        self.assertEqual((runtime / relative).read_text(), "1.2")
        with self.assertRaises(FileExistsError):
            stage_inputs(self.workspace, runtime, [relative])

    def test_resume_rejects_changed_package_or_native_workers(self):
        """Any edited native or high-level model implementation invalidates a prior run."""
        project = self.root / "project"
        files = ["archive/old.zip", "src/btc_mbt/__init__.py", "research/component.py"]
        for name in files:
            dest = project / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("initial")
        write_json(
            project / "research/runtime_map.json",
            {"sources": {"work/component.py": files[2]}, "archive": files[0]},
        )
        workflow = ReplayWorkflow(self.workspace, self.root / "bound", project)
        baseline = source_fingerprint(project)
        write_json(
            workflow.ctx.directory / "run.json",
            {"schema": 1, "workspace": str(self.workspace), "source_sha256": baseline},
        )
        for name in files:
            with self.subTest(name=name):
                (project / name).write_text("changed")
                with self.assertRaisesRegex(ValueError, "Project source changed"):
                    workflow._prepare()
                (project / name).write_text("initial")

    def test_missing_published_result_is_reported(self):
        """A completed status must cover the final delivery, not only internal ledgers."""
        target = self.pipeline.ctx.directory / "results/final.csv"
        target.parent.mkdir(parents=True)
        target.write_text("month,net")
        write_json(self.pipeline.ctx.directory / "run.json", {"schema": 1})
        write_json(
            self.pipeline.receipts / "market.json",
            {"stage": "market", "files": {"results/final.csv": sha256_file(target)}},
        )
        target.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing results/final.csv"):
            self.pipeline.status()
