"""Public entry point for the local BTC research workflow and its verified task history."""

from pathlib import Path

from btc_mbt.compat import project_directory
from ..definition import WorkflowGraph
from .research_workflow import RESEARCH_GRAPH
from ..runtime import RunContext
from ..task_runner import TaskRunner
from ..workspace import check_directory, exclusive_run, prepare_workspace, source_fingerprint

__all__ = ["ReplayWorkflow", "STAGES", "source_fingerprint", "exclusive_run"]
STAGES = RESEARCH_GRAPH.children[""]


class ReplayWorkflow:
    """Run the registered research tree, keeping the six original phase names for callers."""

    def __init__(
        self,
        workspace: Path,
        run_dir: Path,
        project_root: Path | None = None,
        *,
        graph: WorkflowGraph = RESEARCH_GRAPH,
        raw_data: Path | None = None,
    ):
        """Bind a workflow definition to an input snapshot and isolated run directory."""
        self.workspace = Path(workspace).resolve()
        self.raw_data = Path(raw_data).resolve() if raw_data is not None else None
        self.ctx = RunContext(
            Path(run_dir).resolve(), Path(project_root or project_directory()).resolve()
        )
        self.graph = graph
        self.executor = TaskRunner(self.ctx, graph)
        self.receipts = self.executor.receipts

    def plan(self) -> tuple[str, ...]:
        """Return the original top-level phases without touching the file system."""
        return self.graph.children[""]

    def _prepare(self) -> None:
        """Check the run's code and data before dispatching any new activities."""
        prepare_workspace(self.ctx, self.workspace, self.raw_data)

    def _states(self) -> tuple[dict[str, str], dict[str, str]]:
        """Read the verified stage and activity states, respecting parallel sibling groups."""
        check_directory(self.ctx.directory)
        stages, tasks = {}, {}
        for stage in self.plan():
            seal = self.executor.stage_record(stage)
            if seal is not None:
                if "pending" in stages.values():
                    raise ValueError(f"Stage receipt {stage} has an incomplete prerequisite")
                stages[stage] = "complete"
                # Stage-only v1 receipts prove the outputs, not individual historical attempts.
                state = "complete" if "activities" in seal else "covered_by_v1_stage"
                tasks.update(dict.fromkeys(self.graph.leaves(stage), state))
            else:
                states = self.executor.partial_states(stage)
                if "pending" in stages.values() and any(s != "pending" for s in states.values()):
                    raise ValueError(f"Activity in {stage} has an incomplete prerequisite stage")
                tasks.update(states)
                stages[stage] = "pending"
        return stages, tasks

    def status(self, *, tasks: bool = False) -> dict[str, str]:
        """Return phase status, or the last verified state of every activity."""
        stages, activity_states = self._states()
        return activity_states if tasks else stages

    def run(self, through: str | None = None) -> dict[str, str]:
        """Resume the selected dependency prefix; later phases stay pending."""
        allowed = set(self.graph.through(through))
        check_directory(self.ctx.directory)
        self.ctx.directory.mkdir(parents=True, exist_ok=True)
        with exclusive_run(self.ctx.directory):
            states, tasks = self._states()
            self._prepare()
            preflight_done = False
            for stage in self.plan():
                if states[stage] == "complete":
                    continue
                selected = [key for key in self.graph.leaves(stage) if key in allowed]
                if not selected:
                    break
                if not preflight_done and any(
                    tasks[key] != "complete" and self.graph.tasks[key].requires_native
                    for key in selected
                ):
                    from ..prerequisites import check_native_environment

                    check_native_environment()
                    preflight_done = True
                if self.executor.execute_stage(stage, allowed):
                    states[stage] = "complete"
        return states
