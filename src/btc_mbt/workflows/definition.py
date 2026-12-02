"""Pure definitions shared by the workflow planner, runner and status command."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import re

from .runtime import RunContext


@dataclass(frozen=True)
class Activity:
    """An independently restartable operation returning paths to its committed outputs."""

    name: str
    action: Callable[[RunContext], list[str]]
    requires_native: bool = True


@dataclass(frozen=True)
class Workflow:
    """An ordered set of child workflows or activities with stable execution identities.

    A concurrency limit greater than one declares that this group's direct children
    are independent. The parent joins all of them before its next sibling starts.
    """

    name: str
    children: tuple["Workflow | Activity", ...]
    max_concurrency: int = 1


class WorkflowGraph:
    """Validate and index one deterministic tree. All data access belongs to activities."""

    def __init__(self, root: Workflow):
        """Construct stable slash-delimited IDs relative to the root workflow."""
        self.root = root
        self.nodes = {}
        self.children = {}
        self._index("", root)
        self.tasks = {k: v for k, v in self.nodes.items() if isinstance(v, Activity)}

    def _index(self, path: str, node: Workflow | Activity) -> None:
        """Reject ambiguous IDs and empty groups before any side effects occur."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", node.name):
            raise ValueError(f"Invalid workflow or activity name: {node.name!r}")
        if path in self.nodes:
            raise ValueError(f"Duplicate workflow path: {path}")
        self.nodes[path] = node
        if isinstance(node, Workflow):
            if not node.children or node.max_concurrency < 1:
                raise ValueError(f"Empty workflow or invalid concurrency: {path}")
            branches = []
            for child in node.children:
                key = f"{path}/{child.name}" if path else child.name
                self._index(key, child)
                branches.append(key)
            self.children[path] = tuple(branches)

    def leaves(self, path: str) -> Iterator[str]:
        """List activities beneath a workflow in their declared scheduling order."""
        if path not in self.children:
            yield path
        else:
            for child in self.children[path]:
                yield from self.leaves(child)

    def through(self, target: str | None) -> tuple[str, ...]:
        """Select a chronological prefix, including a target workflow's last leaf."""
        if target is None:
            return tuple(self.tasks)
        if target not in self.nodes or not target:
            raise ValueError(f"Unknown workflow or activity: {target}. Use 'plan' to list paths.")
        last = tuple(self.leaves(target))[-1]
        tasks = tuple(self.tasks)
        return tasks[: tasks.index(last) + 1]

    def outline(self) -> str:
        """Show hierarchy, node type and the exact path accepted by --through."""
        lines = [f"{self.root.name} [workflow]"]
        for path, node in self.nodes.items():
            if not path:
                continue
            kind = "activity" if isinstance(node, Activity) else "workflow"
            lines.append(f"{'  ' * (1 + path.count('/'))}{path} [{kind}]")
        return "\n".join(lines)
