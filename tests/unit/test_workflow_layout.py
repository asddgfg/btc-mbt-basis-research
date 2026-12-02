"""Protect the workflow/activities ownership contract when new research tasks are added."""

import ast
from collections import defaultdict
from functools import partial
from importlib import import_module
from inspect import getsourcefile
from pathlib import Path
import unittest

import btc_mbt.workflows
from btc_mbt.workflows.definition import Activity, WorkflowGraph


PACKAGE = Path(btc_mbt.workflows.__file__).resolve().parent


def activity_function(action):
    """Unwrap parameters such as factor, contract or vintage from an activity template."""
    while isinstance(action, partial):
        action = action.func
    return action


def declared_action(call, module):
    """Resolve ordinary and partially bound activity imports directly in their declaration."""
    if len(call.args) < 2:
        return None
    target = call.args[1]
    if (
        isinstance(target, ast.Call)
        and isinstance(target.func, ast.Name)
        and target.func.id == "partial"
    ):
        target = target.args[0]
    if isinstance(target, ast.Name):
        return getattr(module, target.id, None)
    return None  # Runtime-generated activity choices are checked against the actual graph.


class WorkflowLayoutTests(unittest.TestCase):
    def test_each_workflow_owns_a_directory_and_its_private_activity_modules(self):
        """Reject a flat workflow folder or imports of an adjacent workflow's private actions."""
        for source in sorted(PACKAGE.rglob("*.py")):
            # The local executor consumes Workflow objects; only declarations create new ones.
            tree = ast.parse(source.read_text(encoding="utf-8-sig"))
            calls = [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"Workflow", "Activity"}
            ]
            if not calls:
                continue
            with self.subTest(source=source.relative_to(PACKAGE)):
                owner = source.parent
                self.assertTrue(source.name.endswith("_workflow.py"), source)
                self.assertEqual(list(owner.glob("*_workflow.py")), [source])
                self.assertTrue((owner / "activities/__init__.py").is_file(), owner)
                name = ".".join(
                    ("btc_mbt", "workflows", *source.relative_to(PACKAGE).with_suffix("").parts)
                )
                module = import_module(name)
                for call in calls:
                    if call.func.id == "Activity":
                        action = declared_action(call, module)
                        if callable(action):
                            self.assertEqual(
                                Path(getsourcefile(activity_function(action))).resolve().parent,
                                owner / "activities",
                                action.__qualname__,
                            )

    def test_one_registered_activity_implementation_per_file(self):
        """Parameterized instances may share a function; distinct activities must have distinct files."""
        from btc_mbt.workflows.market import CLEANING_GRAPH
        from btc_mbt.workflows.market.raw_data_download import (
            raw_data_download_workflow as download,
        )
        from btc_mbt.workflows.research.research_workflow import RESEARCH_GRAPH
        from btc_mbt.workflows.strategies.fixed_spot_forward.fixed_spot_forward_workflow import FORWARD_GRAPH
        from btc_mbt.workflows.strategies.fixed_spot_selection.fixed_spot_selection_workflow import SELECTION_GRAPH

        implementations = defaultdict(set)
        partitions = {
            "metadata": [Path("combined/contracts.json")],
            "coinbase": [Path("coinbase/BTC-USD_2025-03.parquet")],
            "mbt": [Path("combined/bars/MBTH25.csv.gz")],
        }
        downloads = [
            WorkflowGraph(download.download_definition(partitions, mode))
            for mode in ("archive", "network")
        ]
        for graph in (RESEARCH_GRAPH, CLEANING_GRAPH, SELECTION_GRAPH, FORWARD_GRAPH, *downloads):
            for parent, children in graph.children.items():
                owners = set()
                for path in children:
                    task = graph.nodes[path]
                    if isinstance(task, Activity):
                        func = activity_function(task.action)
                        source = Path(getsourcefile(func)).resolve()
                        self.assertEqual(source.parent.name, "activities", path)
                        self.assertEqual(
                            len(list(source.parent.parent.glob("*_workflow.py"))), 1, path
                        )
                        implementations[source].add(func)
                        owners.add(source.parent.parent)
                self.assertLessEqual(len(owners), 1, parent)
        for module, functions in implementations.items():
            self.assertEqual(len(functions), 1, module)
        activity_files = {
            path for path in PACKAGE.rglob("activities/*.py") if path.name != "__init__.py"
        }
        self.assertSetEqual(set(implementations), activity_files)
