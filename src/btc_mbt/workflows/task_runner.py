"""Local durable execution for activity trees. No worker service is needed on Windows."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from .definition import Activity, WorkflowGraph
from .runtime import RunContext


class TaskRunner:
    """Commit receipts after successful actions and revalidate them on subsequent calls."""

    def __init__(self, ctx: RunContext, graph: WorkflowGraph):
        """Keep task receipts in the same private run as their artifacts."""
        self.ctx = ctx
        self.graph = graph
        self.receipts = ctx.directory / "receipts"

    def _receipt(self, path: str) -> Path:
        """Derive the receipt filename from a validated graph path."""
        if path not in self.graph.tasks:
            raise ValueError(f"Unknown activity: {path}")
        return self.receipts / "activities" / (path + ".json")

    def _verify(self, files: dict[str, str], path: str) -> None:
        """Verify actual artifact bytes, including outputs stored under the results folder."""
        if not files or not isinstance(files, dict):
            raise ValueError(f"Empty or invalid receipt for {path}")
        for name, expected in files.items():
            artifact = self.ctx.artifact(name)
            if not artifact.is_file():
                raise FileNotFoundError(f"Completed {path} is missing {name}")
            if sha256_file(artifact) != expected:
                raise ValueError(f"Completed {path} has changed: {name}")

    def task_record(self, path: str, *, verify: bool = True) -> dict:
        """Return the last attempt; 'started' also covers an interrupted process."""
        marker = self._receipt(path)
        if not marker.exists():
            return {"state": "pending", "attempt": 0}
        record = read_json(marker)
        if (
            record.get("task") != path
            or record.get("state") not in {"started", "failed", "complete"}
            or not isinstance(record.get("attempt"), int)
            or record["attempt"] < 1
        ):
            raise ValueError(f"Invalid activity receipt: {path}")
        if verify and record["state"] == "complete":
            self._verify(record.get("files"), path)
        return record

    def stage_record(self, stage: str) -> dict | None:
        """Accept verified original stage seals as well as new activity-based seals."""
        marker = self.receipts / (stage + ".json")
        if not marker.exists():
            return None
        record = read_json(marker)
        if record.get("stage") != stage:
            raise ValueError(f"Invalid stage receipt: {stage}")
        self._verify(record.get("files"), stage)
        if "activities" in record:
            ids = list(self.graph.leaves(stage))
            if record["activities"] != ids:
                raise ValueError(f"Activity graph changed for sealed stage: {stage}")
            collected = self._collect(ids)
            if collected != record["files"]:
                raise ValueError(f"Activity receipts disagree with sealed stage: {stage}")
        return record

    def partial_states(self, stage: str) -> dict[str, str]:
        """Verify completed activities and their predecessors inside an unfinished stage."""
        states = {}

        def visit(path):
            node = self.graph.nodes[path]
            if isinstance(node, Activity):
                state = self.task_record(path)["state"]
                states[path] = state
                return state
            children = [visit(child) for child in self.graph.children[path]]
            if node.max_concurrency == 1:
                incomplete = False
                for state in children:
                    if incomplete and state != "pending":
                        raise ValueError(f"Activity under {path} has an incomplete prerequisite")
                    incomplete |= state != "complete"
            if all(state == "complete" for state in children):
                return "complete"
            return "pending" if all(state == "pending" for state in children) else "partial"

        visit(stage)
        return states

    def _collect(self, ids) -> dict[str, str]:
        """Collect immutable outputs only after all contributing activities have succeeded."""
        outputs = {}
        for task in ids:
            record = self.task_record(task, verify=False)
            if record["state"] != "complete" or not record.get("files"):
                raise ValueError(f"Missing completed activity: {task}")
            for name, checksum in record["files"].items():
                if name in outputs and outputs[name] != checksum:
                    raise ValueError(f"Activities disagree on the contents of {name}")
                outputs[name] = checksum
        return outputs

    def _activity(self, path: str, activity: Activity) -> None:
        """Recover or execute a single attempt, recording failure without committing partial output."""
        record = self.task_record(path)
        if record["state"] == "complete":
            return
        marker = self._receipt(path)
        attempt = {"task": path, "attempt": record["attempt"] + 1, "state": "started"}
        write_json(marker, attempt)
        print(f"[activity {attempt['attempt']}] {path}", flush=True)
        try:
            outputs = activity.action(self.ctx)
            if not outputs or isinstance(outputs, str):
                raise ValueError(f"Activity produced no artifact list: {path}")
            checksums = {name: sha256_file(self.ctx.artifact(name)) for name in outputs}
        except Exception as error:
            # Do not persist exception text from providers; their URLs can contain credentials.
            write_json(marker, {**attempt, "state": "failed", "error_type": type(error).__name__})
            raise
        write_json(marker, {**attempt, "state": "complete", "files": checksums})

    def _visit(self, path: str, allowed: set[str]) -> None:
        """Schedule sequential children or explicitly independent siblings with a bounded join."""
        node = self.graph.nodes[path]
        if isinstance(node, Activity):
            self._activity(path, node)
            return
        children = [
            child
            for child in self.graph.children[path]
            if any(task in allowed for task in self.graph.leaves(child))
        ]
        if node.max_concurrency == 1 or len(children) < 2:
            for child in children:
                self._visit(child, allowed)
        else:
            with ThreadPoolExecutor(max_workers=node.max_concurrency) as pool:
                jobs = [pool.submit(self._visit, child, allowed) for child in children]
                try:
                    for job in jobs:
                        job.result()
                except BaseException:
                    for job in jobs:
                        job.cancel()
                    raise

    def execute_stage(self, stage: str, allowed: set[str]) -> bool:
        """Seal a stage only when the selected prefix encompasses its entire subtree."""
        self._visit(stage, allowed)
        ids = list(self.graph.leaves(stage))
        if not set(ids).issubset(allowed):
            return False
        hashes = self._collect(ids)
        # A later action must not overwrite an earlier action's evidenced bytes.
        self._verify(hashes, stage)
        write_json(
            self.receipts / (stage + ".json"),
            {
                "stage": stage,
                "activities": ids,
                "files": hashes,
            },
        )
        return True
