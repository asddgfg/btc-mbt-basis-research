"""Bind standalone market cleaning to its source bundle, output directory and checkpoints."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from btc_mbt.compat import package_directory
from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from btc_mbt.workflows.runtime import RunContext
from btc_mbt.workflows.task_runner import TaskRunner
from btc_mbt.workflows.workspace import exclusive_run
from ..utils.raw_inventory import verify_raw_bundle
from .standalone_cleaning_workflow import CLEANING_GRAPH


@dataclass(frozen=True)
class CleaningContext(RunContext):
    """Bind the standard cleaning activities directly to the input bundle and output folder."""

    bundle: Path

    @property
    def bitcoin(self) -> Path:
        """Read both raw feeds from the verified bundle."""
        return self.bundle

    @property
    def study(self) -> Path:
        """Write clean parquet under market/clean inside the chosen output folder."""
        return self.directory

    @property
    def runtime(self) -> Path:
        """Use the output directory as the subprocess working directory."""
        return self.directory

    def workflow_worker(self, relative: str) -> Path:
        """Execute the same worker as the full research run, directly from its code package."""
        return package_directory(self.project) / "workflows" / Path(relative)


def _package_digest(package: Path) -> str:
    """Bind retries to the exact checkout without requiring a licensed research archive."""
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256_file(source)))
    return digest.hexdigest()


def clean_raw_data(
    bundle: Path, output: Path, project: Path, *, through: str | None = None
) -> Path:
    """Verify inputs and resume the shared cleaning activities, independently of any backtest."""
    bundle, output = bundle.resolve(strict=True), output.resolve()
    if output.is_relative_to(bundle) or bundle.is_relative_to(output):
        raise ValueError("Use separate directories for raw data and cleaning outputs")
    allowed = set(CLEANING_GRAPH.through(through))
    verify_raw_bundle(bundle)
    identity = {
        "workflow": "data_cleaning",
        "raw_manifest_sha256": sha256_file(bundle / "raw_data_manifest.json"),
        "package_sha256": _package_digest(package_directory(project)),
    }
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_run(output):
        marker = output / "cleaning_run.json"
        if marker.is_file():
            if read_json(marker) != identity:
                raise ValueError(
                    "Cleaning code or market inputs changed; use a fresh output directory"
                )
        else:
            if any(child.name != ".workflow.lock" for child in output.iterdir()):
                raise FileExistsError("Use an empty or previously initialized cleaning directory")
            write_json(marker, identity)
        runner = TaskRunner(CleaningContext(output, project, bundle), CLEANING_GRAPH)
        if runner.stage_record("data_cleaning") is None:
            runner.partial_states("data_cleaning")
            runner.execute_stage("data_cleaning", allowed)
    return output / "market/clean"
