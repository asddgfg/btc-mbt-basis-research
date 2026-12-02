"""Materialize a private source tree for research engines with location-relative imports."""

import hashlib
from contextlib import contextmanager
import json
import os
import shutil
import sysconfig
from pathlib import Path, PurePosixPath
from uuid import uuid4
from zipfile import ZipFile

from btc_mbt.utils.artifacts import read_json, sha256_file


@contextmanager
def staging_directory(parent: Path, prefix: str):
    """Give an atomic publication directory the same inherited access as its run.

    On Windows, mkdtemp uses an owner-only ACL that survives a rename and
    prevents the interactive user from resuming a run created by a worker.
    """
    parent = parent.resolve(strict=True)
    stage = parent / (prefix + uuid4().hex)
    if stage.parent != parent:
        raise ValueError("Staging must stay directly under the run directory")
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.exists():
            if stage.resolve().parent != parent or stage.resolve() != stage:
                raise ValueError("Staging path was redirected during execution")
            shutil.rmtree(stage)


def project_directory() -> Path:
    """Find the research assets in a source checkout, wheel install or pip --target directory."""
    module = Path(__file__).resolve()
    candidates = (
        module.parents[2],
        module.parents[1] / "share/btc_mbt_research",
        Path(sysconfig.get_path("data")) / "share/btc_mbt_research",
    )
    for candidate in candidates:
        if (candidate / "research/runtime_map.json").is_file():
            return candidate
    return module.parents[2]  # CLI help and report commands also work without native assets.


def package_directory(project_root: Path) -> Path:
    """Locate the Python implementation paired with an editable or installed research bundle."""
    checkout = Path(project_root) / "src/btc_mbt"
    return checkout if checkout.is_dir() else Path(__file__).resolve().parent


def _relative(name: str) -> Path:
    """Accept only normalized relative paths in the release's runtime index."""
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != name
        or ".." in path.parts
        or ":" in name
        or "\\" in name
    ):
        raise ValueError(f"Invalid research source path: {name}")
    return Path(*path.parts)


def legacy_archive(project_root: Path, index: dict) -> Path:
    """Resolve the privately supplied native snapshot without assuming a checkout path."""
    configured = os.environ.get("BTC_MBT_LEGACY_ARCHIVE")
    if configured:
        archive = Path(configured).expanduser().resolve()
    elif index.get("archive"):
        # Private installations may declare a checkout-relative snapshot in their index.
        archive = project_root / _relative(index["archive"])
    else:
        raise FileNotFoundError("Set BTC_MBT_LEGACY_ARCHIVE to your registered native source ZIP.")
    if not archive.is_file():
        raise FileNotFoundError("Set BTC_MBT_LEGACY_ARCHIVE to an existing registered source ZIP.")
    return archive


def _write_snapshot(archive: Path, target: Path) -> None:
    """Restore the old native file layout in isolation, verifying every archived source."""
    with ZipFile(archive) as zipped:
        hashes = json.loads(zipped.read("file_sha256.json"))
        if set(zipped.namelist()) != set(hashes) | {"file_sha256.json"}:
            raise ValueError("Historical release inventory does not match its manifest")
        for name, expected in hashes.items():
            relative = _relative(name)
            data = zipped.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Historical source checksum differs: {name}")
            if relative.parts[0] in {"work", "outputs"}:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)


def materialize_sources(project_root: Path, destination: Path) -> Path:
    """Install the registered native tree plus the current editable workers in a fresh directory.

    The archived research locates some modules using their filenames and original
    neighbours. Recreate that layout per run so two experiments cannot edit each
    other's scripts. Edits under research/ take precedence over the historical code.
    """
    project_root = Path(project_root).resolve(strict=True)
    destination = Path(destination).resolve()
    index = read_json(project_root / "research/runtime_map.json")
    archive = legacy_archive(project_root, index)
    if sha256_file(archive) != index["archive_sha256"]:
        raise ValueError("Historical source archive checksum differs")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Runtime directory already contains files: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(destination.parent, ".btc-sources-") as scratch:
        staged = Path(scratch) / "runtime"
        staged.mkdir()
        _write_snapshot(archive, staged)
        for original, canonical in index["sources"].items():
            source = (project_root / _relative(canonical)).resolve(strict=True)
            if not source.is_relative_to(project_root):
                raise ValueError(f"Source outside the project: {source}")
            dest = staged / _relative(original)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        if destination.is_dir():
            destination.rmdir()  # Only succeeds on an empty directory.
        os.rename(staged, destination)
    return destination
