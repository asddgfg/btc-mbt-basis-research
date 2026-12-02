"""Isolated proofs for independently restartable child workflows and source compatibility."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from btc_mbt.workflows.definition import Activity, Workflow, WorkflowGraph
from btc_mbt.workflows.runtime import RunContext
from btc_mbt.workflows.task_runner import TaskRunner
from btc_mbt.workflows.workspace import prepare_workspace, source_fingerprint


class TaskRunnerTests(unittest.TestCase):
    """Exercise the real checkpoint runner with tiny deterministic activities."""

    def setUp(self):
        """Separate checkpoint state for every test."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ctx = RunContext(Path(tmp.name) / "run", Path(tmp.name) / "project")
        self.calls = []

    def activity(self, name, before=None):
        """Create an idempotent activity with one independently hashable result."""

        def write(ctx):
            self.calls.append(name)
            if before is not None:
                before()
            write_json(ctx.study / (name + ".json"), {"value": name})
            return [name + ".json"]

        return Activity(name, write, requires_native=False)

    def runner(self, *children):
        """Construct a single stage with arbitrary nested dependencies."""
        graph = WorkflowGraph(Workflow("study", (Workflow("market", children),)))
        return TaskRunner(self.ctx, graph)

    def test_resume_from_failed_child_without_repeating_prior_activity(self):
        """A failed attempt can be retried while an upstream month remains sealed."""
        first = self.activity("first")
        attempts = iter([False, True])

        def sometimes_fails():
            if not next(attempts):
                raise RuntimeError("worker stopped")

        second = self.activity("second", sometimes_fails)
        runner = self.runner(Workflow("month", (first, second)), self.activity("publish"))
        all_tasks = set(runner.graph.through(None))
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            runner.execute_stage("market", all_tasks)
        self.assertFalse((runner.receipts / "market.json").exists())
        self.assertEqual(runner.partial_states("market")["market/month/second"], "failed")
        self.assertTrue(runner.execute_stage("market", all_tasks))
        self.assertEqual(self.calls, ["first", "second", "second", "publish"])
        self.assertEqual(runner.task_record("market/month/second")["attempt"], 2)
        self.assertEqual(runner.stage_record("market")["activities"], list(runner.graph.tasks))

    def test_stop_inside_child_then_detect_modified_checkpoint(self):
        """A partial --through must not mark the parent complete; detect tampering on restart."""
        runner = self.runner(Workflow("month", (self.activity("build"), self.activity("publish"))))
        self.assertFalse(
            runner.execute_stage("market", set(runner.graph.through("market/month/build")))
        )
        self.assertEqual(self.calls, ["build"])
        write_json(self.ctx.study / "build.json", {"value": "changed"})
        with self.assertRaisesRegex(ValueError, "has changed"):
            runner.partial_states("market")
        with self.assertRaisesRegex(ValueError, "Unknown workflow"):
            runner.graph.through("market/absent")

    def test_declared_parallel_children_join_before_later_activity(self):
        """Independent model fits run together; the downstream report waits for both."""
        gate = Barrier(2, timeout=15)
        runner = self.runner(
            Workflow(
                "factors",
                (self.activity("cs", gate.wait), self.activity("ohl", gate.wait)),
                max_concurrency=2,
            ),
            self.activity("join"),
        )
        runner.execute_stage("market", set(runner.graph.tasks))
        self.assertEqual(set(self.calls[:2]), {"cs", "ohl"})
        self.assertEqual(self.calls[-1], "join")
        self.assertIsNotNone(runner.stage_record("market"))

    def test_duplicate_or_unsafe_activity_ids_fail_before_io(self):
        """Two children cannot claim the same path or escape the receipt directory."""
        for pair in [(self.activity("a"), self.activity("a")), (self.activity("../a"),)]:
            with self.assertRaises(ValueError):
                self.runner(*pair)
        self.assertFalse(self.ctx.directory.exists())

    def test_legacy_schema_accepts_only_matching_staged_numerical_code(self):
        """Preserve legacy provenance and never adopt a different numerical implementation."""
        p, rt = self.ctx.project, self.ctx.runtime
        worker = p / "research/worker.py"
        for path in (
            worker,
            p / "archive.zip",
            p / "src/btc_mbt/accounting.py",
            p / "src/btc_mbt/workflows/pipeline.py",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("v1", encoding="utf8")
        write_json(
            p / "research/runtime_map.json",
            {"archive": "archive.zip", "sources": {"work/run.py": "research/worker.py"}},
        )
        old = source_fingerprint(p)
        shutil.copytree(p / "src", rt / "src")
        (rt / "work").mkdir()
        shutil.copyfile(worker, rt / "work/run.py")
        write_json(rt / "input_inventory.json", {})
        write_json(
            self.ctx.directory / "run.json",
            {
                "schema": 1,
                "workspace": str(p),
                "source_sha256": old,
                "inventory_sha256": sha256_file(rt / "input_inventory.json"),
            },
        )
        (p / "src/btc_mbt/workflows/pipeline.py").write_text("v2")
        (p / "src/btc_mbt/accounting.py").write_text("different-fees")
        with self.assertRaisesRegex(ValueError, "numerical"):
            prepare_workspace(self.ctx, p)
        (p / "src/btc_mbt/accounting.py").write_text("v1")
        prepare_workspace(self.ctx, p)
        record = read_json(self.ctx.directory / "run.json")
        self.assertEqual((record["schema"], record["v1_source_sha256"]), (2, old))
        self.assertEqual(record["source_sha256"], source_fingerprint(p))
