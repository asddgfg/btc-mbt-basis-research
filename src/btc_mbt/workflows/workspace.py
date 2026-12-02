"""Provision an isolated source and input snapshot, and guard compatibility on resume."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil

from btc_mbt.compat import legacy_archive, materialize_sources, package_directory, staging_directory
from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from .inputs import input_inventory, stage_inputs
from .runtime import RunContext

# This pair identifies the original tape and its function extraction for the
# cleaning/rolling activities. Keep the exception byte-specific on both sides.
_TAPE_EXTRACTION = (
    "fdd1c50c73f9c576560387476769d00dd5640adacc278160b5306cecc0048205",
    "34275a96eaad5a14892c29eda3ccd5b38c2e4514f5f85ad9bf1b052e596d8d09",
)


def source_fingerprint(project: Path, package: Path | None = None) -> str:
    """Hash the registered research implementations, source archive and orchestration package."""
    index_path = project / "research/runtime_map.json"
    index = read_json(index_path)
    assets = {index_path}
    assets.update(project / path for path in index["sources"].values())
    sources = {path.relative_to(project).as_posix(): path for path in assets}
    sources["private/native-source.zip"] = legacy_archive(project, index)
    package = package if package is not None else package_directory(project)
    for path in package.rglob("*.py"):
        sources["src/btc_mbt/" + path.relative_to(package).as_posix()] = path
    digest = hashlib.sha256()
    for name, path in sorted(sources.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def verify_snapshot_sources(ctx: RunContext, expected: str) -> None:
    """Validate the staged package and native entry points that the child processes execute."""
    pinned = ctx.runtime / "src/btc_mbt"
    if not pinned.is_dir() or source_fingerprint(ctx.project, pinned) != expected:
        raise ValueError(
            "Project source changed or the pinned runtime is unavailable; choose a fresh run"
        )
    for old, new in read_json(ctx.project / "research/runtime_map.json")["sources"].items():
        if sha256_file(ctx.runtime / old) != sha256_file(ctx.project / new):
            raise ValueError(f"Staged native worker changed: {old}; choose a fresh run")


def verify_v1_source(ctx: RunContext, previous: str) -> None:
    """Adopt old stage seals only if their pinned numerical code and workers still match.

    Recompute the old fingerprint with the run's staged package and the current
    registered workers. Changing an estimator, account or archived implementation
    requires a new run. Only orchestration, checkout loading and CLI may differ.
    """
    pinned = ctx.runtime / "src/btc_mbt"
    verify_snapshot_sources(ctx, previous)

    def economic_files(root):
        return {
            path.relative_to(root).as_posix(): sha256_file(path)
            for path in root.rglob("*.py")
            if path.relative_to(root).parts[0] not in {"workflows", "compat.py", "cli.py"}
        }

    original = economic_files(pinned)
    current = economic_files(package_directory(ctx.project))
    tape = "market/tape.py"
    if (original.get(tape), current.get(tape)) == _TAPE_EXTRACTION:
        # Market-stage seals are independently checked against their actual bytes.
        original[tape] = current[tape]
    if original != current:
        raise ValueError("Project source changed in the numerical package; choose a fresh run")


@contextmanager
def exclusive_run(directory: Path):
    """Hold the same OS-owned lock as the v1 launcher for the duration of this run."""
    with (directory / ".workflow.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process owns this run: {directory}") from exc
        yield


def check_directory(directory: Path) -> None:
    """Do not adopt another experiment's populated directory as a new run."""
    if directory.exists() and not directory.is_dir():
        raise NotADirectoryError(str(directory))
    if directory.is_dir() and not (directory / "run.json").is_file():
        if any(p.name != ".workflow.lock" for p in directory.iterdir()):
            raise FileExistsError(f"Use a new run directory; unrelated files exist in {directory}")


def verify_inventory(runtime: Path, record: dict) -> None:
    """Recheck linked inputs on resume; an edit to an original hard link must be detected."""
    manifest = runtime / "input_inventory.json"
    if not manifest.is_file() or sha256_file(manifest) != record.get("inventory_sha256"):
        raise ValueError("Private runtime is incomplete; choose a new run directory")
    for name, expected in read_json(manifest).items():
        path = runtime / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Registered input changed: {name}; start a fresh run")


def prepare_workspace(ctx: RunContext, workspace: Path, raw_data: Path | None = None) -> None:
    """Stage sources and inputs atomically, or verify and reuse the existing snapshot."""
    marker = ctx.directory / "run.json"
    fingerprint = source_fingerprint(ctx.project)
    if marker.exists():
        record = read_json(marker)
        if record.get("schema") not in (1, 2) or record.get("workspace") != str(workspace):
            raise ValueError("Existing run belongs to another workflow or workspace")
        previous = record.get("source_sha256")
        if raw_data is not None and (
            record.get("raw_data") != str(raw_data)
            or record.get("raw_manifest_sha256") != sha256_file(raw_data / "raw_data_manifest.json")
        ):
            raise ValueError(
                "Raw data bundle differs from the one registered for this run; use a new run"
            )
        if record["schema"] == 1 and previous != fingerprint:
            verify_v1_source(ctx, previous)
        elif previous != fingerprint:
            raise ValueError(
                "Project source changed since this run began; choose a fresh run directory"
            )
    else:
        record = {
            "schema": 2,
            "workspace": str(workspace),
            "source_sha256": fingerprint,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if raw_data is not None:
            record.update(
                raw_data=str(raw_data),
                raw_manifest_sha256=sha256_file(raw_data / "raw_data_manifest.json"),
            )
        write_json(marker, record)

    if ctx.runtime.exists():
        if record["schema"] == 2:
            verify_snapshot_sources(ctx, record.get("v1_source_sha256", fingerprint))
        verify_inventory(ctx.runtime, record)
        if record["schema"] == 1:
            write_json(
                marker,
                {
                    **record,
                    "schema": 2,
                    "v1_source_sha256": record["source_sha256"],
                    "source_sha256": fingerprint,
                },
            )
        return

    overrides = None
    if record.get("raw_data"):
        from .market import verify_raw_bundle

        bundle = Path(record["raw_data"])
        if sha256_file(bundle / "raw_data_manifest.json") != record["raw_manifest_sha256"]:
            raise ValueError("Raw bundle changed before staging")
        overrides = verify_raw_bundle(bundle)
    inventory = input_inventory(workspace, overrides)
    with staging_directory(ctx.directory, ".stage-") as tmp:
        staged = tmp / "runtime"
        materialize_sources(ctx.project, staged)
        package = package_directory(ctx.project)
        for original in package.rglob("*.py"):
            target = staged / "src/btc_mbt" / original.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        stage_inputs(workspace, staged, inventory, overrides)
        manifest = staged / "input_inventory.json"
        write_json(manifest, {p.as_posix(): sha256_file(staged / p) for p in inventory})
        write_json(marker, {**record, "inventory_sha256": sha256_file(manifest)})
        staged.replace(ctx.runtime)
