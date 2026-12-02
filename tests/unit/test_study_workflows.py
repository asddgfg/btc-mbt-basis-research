"""Regressions for native study workflows, their restart boundaries and calendar isolation."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from btc_mbt.utils.artifacts import write_json
from btc_mbt.workflows.definition import Workflow, WorkflowGraph
from btc_mbt.workflows.models import FIT_WORKFLOW
from btc_mbt.workflows.models.universe import FACTORS, VINTAGES
from btc_mbt.workflows.models.fit_artifacts import fold_outputs
from btc_mbt.workflows.models.factor_training.activities.register_model_grid import (
    register_model_grid,
)
from btc_mbt.workflows.models.vintage.activities.fit_estimators import train_vintage
from btc_mbt.workflows.models.vintage.workers.ordered_training_worker import estimate
from btc_mbt.workflows.reporting import RECONCILE_WORKFLOW
from btc_mbt.workflows.runtime import RunContext
from btc_mbt.workflows.strategies import FREEZE_WORKFLOW, REPLAY_WORKFLOW, SELECT_WORKFLOW
from btc_mbt.workflows.strategies.monthly_signal.workers.ordered_arbitrage_worker import (
    owned_month,
    process_running,
)


class StudyWorkflowTests(unittest.TestCase):
    """Exercise the scientific boundaries without running the neural network trainer."""

    def setUp(self):
        """Give every test an isolated native work tree."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.ctx = RunContext(root, root)

    def test_development_months_are_durable_and_precede_holdout(self):
        """Every development month is selectable and cannot schedule a holdout activity."""
        graph = WorkflowGraph(
            Workflow(
                "study",
                (
                    FIT_WORKFLOW,
                    SELECT_WORKFLOW,
                    FREEZE_WORKFLOW,
                    REPLAY_WORKFLOW,
                    RECONCILE_WORKFLOW,
                ),
            )
        )
        month_groups = {
            key.rsplit("/", 1)[-1]
            for key, node in graph.nodes.items()
            if key.startswith("select/") and isinstance(node, Workflow)
        }
        self.assertEqual(set(VINTAGES), {m for m in month_groups if m.startswith("2025-")})
        self.assertTrue(all("2026" not in p for p in graph.through("freeze")))
        self.assertTrue(all(not p.startswith("replay/") for p in graph.through("freeze")))
        self.assertTrue(any(p.startswith("replay/") for p in graph.through("replay")))

    def test_first_vintage_does_not_train_future_folds(self):
        """A partial run through the first factor-month must stop before the next vintage."""
        graph = WorkflowGraph(Workflow("study", (FIT_WORKFLOW,)))
        factor = FACTORS[0]
        prefix = f"fit/factor_training/fit_factors/{factor}"
        target = f"{prefix}/{VINTAGES[0]}"
        tasks = tuple(path for path in graph.through(target) if "/fit_factors/" in path)
        self.assertEqual(tasks, (f"{target}/fit_estimators",))

    def test_interrupted_month_rebuilds_only_its_orphaned_proof(self):
        """A native JSON completion flag must not hide missing weights when a fold resumes."""
        month = VINTAGES[0]
        forecast, metadata, weights = fold_outputs("CS", month)
        for path in (forecast, metadata):
            output = self.ctx.artifact(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}")

        def fit(factor, months):
            self.assertEqual((factor, months), ("CS", [month]))
            self.assertFalse(self.ctx.artifact(metadata).exists())
            write_json(
                self.ctx.artifact(metadata),
                {"fresh_run": "20261125", "network_parameters": 1, "gaussian_variances": [1]},
            )
            path = self.ctx.artifact(weights)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"weights")

        saved_path = sys.path[:]
        self.addCleanup(sys.path.__setitem__, slice(None), saved_path)

        def invoke(_, native_directory, method_flag, factor, months_flag, vintage):
            self.assertEqual((method_flag, months_flag), ("--method", "--months"))
            with patch.dict(sys.modules, {"fresh": SimpleNamespace(train=fit)}):
                estimate(native_directory, factor, vintage)

        with (
            patch.object(RunContext, "workflow_worker", return_value=Path("trainer")),
            patch.object(RunContext, "native", side_effect=invoke) as native,
        ):
            self.assertEqual(train_vintage(self.ctx, "CS", month), [forecast, metadata, weights])
            # Resume should not start another native process for the completed vintage.
            train_vintage(self.ctx, "CS", month)
        native.assert_called_once_with(
            Path("trainer"), self.ctx.study / "upstream", "--method", "CS", "--months", month
        )

    def test_grid_join_requires_weights_for_each_of_ninety_suites(self):
        """Refuse the grid manifest until the final factor-month is fully committed."""
        for factor in FACTORS:
            for month in VINTAGES:
                forecast, metadata, weights = fold_outputs(factor, month)
                for file in (forecast, weights):
                    path = self.ctx.artifact(file)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"fixture")
                write_json(
                    self.ctx.artifact(metadata),
                    {
                        "fresh_run": "20261125",
                        "network_parameters": [1],
                        "gaussian_variances": [1.0],
                    },
                )
        missing = self.ctx.artifact(fold_outputs(FACTORS[-1], VINTAGES[-1])[-1])
        missing.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing fitted"):
            register_model_grid(self.ctx)
        self.assertFalse(self.ctx.artifact("upstream/fits_ready.json").exists())
        missing.write_bytes(b"weights")
        (manifest,) = register_model_grid(self.ctx)
        self.assertEqual(self.ctx.read(manifest)["suites"], 90)

    def test_live_calibration_owner_is_untouched(self):
        """Resuming a run must not steal a legacy process's marker."""
        directory = self.ctx.study / "arb"
        marker = directory / "locks/2025-03.lock"
        marker.parent.mkdir(parents=True)
        marker.write_text(str(os.getpid()))
        self.assertTrue(process_running(os.getpid()))
        with (
            self.assertRaisesRegex(RuntimeError, "still running"),
            owned_month(directory, "2025-03"),
        ):
            self.fail("A live lock was stolen")
        self.assertEqual(marker.read_text(), str(os.getpid()))

    def test_dead_calibration_owner_can_be_recovered(self):
        """The next month attempt claims an abandoned marker and releases it on error."""
        directory = self.ctx.study / "arb"
        marker = directory / "locks/2025-03.lock"
        marker.parent.mkdir(parents=True)
        marker.write_text("12345")
        with patch(
            "btc_mbt.workflows.strategies.monthly_signal.workers.ordered_arbitrage_worker.process_running",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"), owned_month(directory, "2025-03"):
                self.assertEqual(marker.read_text(), str(os.getpid()))
                raise RuntimeError("native writer failed")
        self.assertFalse(marker.exists())

    def test_lower_calibration_rebuilds_an_orphaned_threshold_table(self):
        """A leftover CSV must not skip recalculation of the corresponding signal table."""
        from btc_mbt.workflows.strategies.monthly_signal.activities.calibrate_arbitrage_signals import (
            arbitrage_signals,
        )

        stray = self.ctx.artifact("arb/is_alarms/2025-03.csv")
        stray.parent.mkdir(parents=True)
        stray.write_text("partial")
        script = Path("worker")
        with (
            patch.object(RunContext, "workflow_worker", return_value=script),
            patch.object(RunContext, "native") as native,
        ):
            outputs = arbitrage_signals(self.ctx, "2025-03")
        native.assert_called_once_with(script, self.ctx.study / "arb", "2025-03")
        self.assertEqual(outputs, ["arb/is_alarms/2025-03.parquet", "arb/is_alarms/2025-03.csv"])

    def test_replacement_rebuilds_a_missing_signal_table(self):
        """One native invocation shares a grid and recovers incomplete upper signal outputs."""
        from btc_mbt.workflows.strategies.monthly_signal.activities.calibrate_replacement_signals import (
            replacement_signals,
        )

        csv = self.ctx.artifact("long/work/btc_reselect_2025/core/2025-03.csv")
        csv.parent.mkdir(parents=True)
        csv.write_text("left by interruption")
        with patch.object(RunContext, "worker") as native:
            outputs = replacement_signals(self.ctx, "2025-03")
        native.assert_called_once_with(
            "long/rerun.py",
            "month",
            "--stage",
            "core",
            "--month",
            "2025-03",
        )
        self.assertFalse(csv.exists())
        self.assertEqual(len(outputs), 8)

    def test_forward_checks_the_sealed_policy_after_worker_completion(self):
        """Reject a forward worker that changes the selected development parameters."""
        from btc_mbt.utils.artifacts import sha256_file
        from btc_mbt.workflows.strategies.forward_replay.activities.replay_frozen_replacement import (
            replay_replacement,
        )
        from btc_mbt.workflows.strategies.policy_freeze.seals import POLICIES

        for path in POLICIES.values():
            write_json(self.ctx.artifact(path), {"year": 2025})
        digests = {name: sha256_file(self.ctx.artifact(path)) for name, path in POLICIES.items()}
        write_json(self.ctx.artifact("frozen_policies.json"), digests)

        def edit_frozen_policy(*_):
            """Simulate a forward worker mutating its development parameters."""
            write_json(self.ctx.artifact(POLICIES["replacement"]), {"year": 2026})

        with (
            patch.object(RunContext, "worker", side_effect=edit_frozen_policy),
            self.assertRaisesRegex(ValueError, "Frozen replacement policy changed"),
        ):
            replay_replacement(self.ctx)
