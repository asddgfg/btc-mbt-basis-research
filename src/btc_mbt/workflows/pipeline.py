"""Execute the registered BTC study in order, using a private, resumable run directory."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from btc_mbt.compat import legacy_archive, materialize_sources, package_directory, project_directory
from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from .inputs import input_inventory, stage_inputs
from .runtime import RunContext
from .steps import STEPS

STAGES = tuple(STEPS)


def source_fingerprint(project: Path) -> str:
    """Identify the checkout's library, its mapped research workers and the historical archive."""
    index_path = project / "research/runtime_map.json"
    index = read_json(index_path)
    assets = {index_path}
    assets.update(project / path for path in index["sources"].values())
    sources = {path.relative_to(project).as_posix(): path for path in assets}
    # Link the run to the bytes of the private snapshot, independent of its local name.
    sources["private/native-source.zip"] = legacy_archive(project, index)
    package = package_directory(project)
    for path in package.rglob("*.py"):
        sources["src/btc_mbt/" + path.relative_to(package).as_posix()] = path
    digest = hashlib.sha256()
    for name, path in sorted(sources.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


@contextmanager
def exclusive_run(directory: Path):
    """Use an OS-owned byte lock, which is released even if a worker process crashes."""
    with (directory / ".workflow.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                """Lock the first byte without blocking another CLI invocation indefinitely."""
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def lock():
                """Request a nonblocking exclusive flock until the descriptor is closed."""
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        try:
            lock()
        except OSError as exc:
            raise RuntimeError(f"Another process owns this run: {directory}") from exc
        yield


class ReplayWorkflow:
    """Rebuild both BTC strategies from the registered source files and local inputs."""

    def __init__(self, workspace: Path, run_dir: Path, project_root: Path | None = None):
        """Bind the input workspace, freshly created work area, and editable project."""
        self.workspace = Path(workspace).resolve()
        self.ctx = RunContext(
            Path(run_dir).resolve(), Path(project_root or project_directory()).resolve()
        )
        self.receipts = self.ctx.directory / "receipts"

    def plan(self) -> tuple[str, ...]:
        """Return the fixed execution order without reading data or creating directories."""
        return STAGES

    def _check_directory(self) -> None:
        """Distinguish resumable private runs from directories containing unrelated work."""
        directory = self.ctx.directory
        if directory.exists() and not directory.is_dir():
            raise NotADirectoryError(str(directory))
        if directory.exists() and not (directory / "run.json").is_file():
            if any(p.name != ".workflow.lock" for p in directory.iterdir()):
                raise FileExistsError(
                    f"Use a new run directory; unrelated files exist in {directory}"
                )

    def _prepare(self) -> None:
        """Stage editable workers and read-only input families, with atomic publication."""
        marker = self.ctx.directory / "run.json"
        fingerprint = source_fingerprint(self.ctx.project)
        if marker.exists():
            record = read_json(marker)
            if record.get("schema") != 1 or record.get("workspace") != str(self.workspace):
                raise ValueError("Existing run belongs to another workflow or workspace")
            if record.get("source_sha256") != fingerprint:
                raise ValueError(
                    "Project source changed since this run began; choose a fresh run directory"
                )
        else:
            record = {
                "schema": 1,
                "workspace": str(self.workspace),
                "source_sha256": fingerprint,
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            write_json(marker, record)
        if self.ctx.runtime.exists():
            manifest = self.ctx.runtime / "input_inventory.json"
            if not manifest.is_file() or sha256_file(manifest) != record.get("inventory_sha256"):
                raise ValueError("Private runtime is incomplete; choose a new run directory")
            # Input hard links share bytes with the archive. An externally edited
            # reference file must never be mixed with already fitted vintages.
            for name, expected in read_json(manifest).items():
                path = self.ctx.runtime / name
                if not path.is_file() or sha256_file(path) != expected:
                    raise ValueError(f"Registered input changed: {name}; start a fresh run")
            return
        inventory = input_inventory(self.workspace)
        with TemporaryDirectory(prefix=".stage-", dir=self.ctx.directory) as tmp:
            staged = Path(tmp) / "runtime"
            materialize_sources(self.ctx.project, staged)
            package = package_directory(self.ctx.project)
            for src in package.rglob("*.py"):
                dst = staged / "src/btc_mbt" / src.relative_to(package)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            stage_inputs(self.workspace, staged, inventory)
            manifest = staged / "input_inventory.json"
            write_json(manifest, {p.as_posix(): sha256_file(staged / p) for p in inventory})
            record["inventory_sha256"] = sha256_file(manifest)
            write_json(marker, record)
            staged.replace(self.ctx.runtime)

    def status(self) -> dict[str, str]:
        """Validate every completed stage's receipts and report the first unfinished stage onward."""
        self._check_directory()
        states = {}
        for name in STAGES:
            marker = self.receipts / f"{name}.json"
            if not marker.exists():
                states[name] = "pending"
                continue
            if "pending" in states.values():
                raise ValueError(f"Stage receipt {name} has an incomplete prerequisite")
            recorded = read_json(marker)
            if recorded.get("stage") != name or not recorded.get("files"):
                raise ValueError(f"Invalid {name} receipt")
            for relative, expected in recorded["files"].items():
                path = self.ctx.artifact(relative)
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Completed stage {name} is missing {relative}; start a fresh run"
                    )
                if expected != sha256_file(path):
                    raise ValueError(f"Completed stage {name} has changed: {relative}")
            states[name] = "complete"
        return states

    def run(self, through: str | None = None) -> dict[str, str]:
        """Run pending stages in order, stopping only at the requested inclusive boundary."""
        if through is not None and through not in STAGES:
            raise ValueError(f"Unknown stage {through!r}; choose one of {STAGES}")
        stop = through or STAGES[-1]
        self._check_directory()
        self.ctx.directory.mkdir(parents=True, exist_ok=True)
        with exclusive_run(self.ctx.directory):
            self._check_directory()
            states = self.status()
            requested = STAGES[: STAGES.index(stop) + 1]
            if any(states[name] == "pending" and name != "reconcile" for name in requested):
                from .prerequisites import check_native_environment

                check_native_environment()
            self._prepare()
            for name, perform in STEPS.items():
                if states[name] == "pending":
                    outputs = perform(self.ctx)
                    hashes = {p: sha256_file(self.ctx.artifact(p)) for p in outputs}
                    write_json(self.receipts / f"{name}.json", {"stage": name, "files": hashes})
                    states[name] = "complete"
                if name == stop:
                    break
        return states
