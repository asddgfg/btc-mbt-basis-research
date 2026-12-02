"""Private file layout and subprocess boundary for the versioned native research scripts."""

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from btc_mbt.compat import package_directory
from .prerequisites import external_roots
from btc_mbt.utils.artifacts import read_json


@dataclass(frozen=True)
class RunContext:
    """Locate the market, models and ledgers for one isolated pipeline invocation."""

    directory: Path
    project: Path

    @property
    def runtime(self) -> Path:
        """Return the private layout expected by the original account and estimation code."""
        return self.directory / "runtime"

    @property
    def study(self) -> Path:
        """Return the private native writers' work directory."""
        return self.runtime / "work/full_rerun_20261125"

    @property
    def bitcoin(self) -> Path:
        """Return the registered BTC market code and attached raw inputs."""
        return self.runtime / "work/btc_mbt_2025_2026"

    def read(self, relative: str):
        """Read one of this run's native receipts."""
        return read_json(self.study / relative)

    def artifact(self, relative: str) -> Path:
        """Resolve a receipt reference within either the published outputs or native run."""
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.drive:
            raise ValueError(f"Invalid workflow artifact: {relative}")
        root = self.directory if path.parts[0] == "results" else self.study
        target = (root / path).resolve()
        if not target.is_relative_to(root.resolve()):
            raise ValueError(f"Artifact resolves outside the run: {relative}")
        return target

    def files(self, pattern: str) -> list[str]:
        """List a required family of generated native files under the private study."""
        paths = sorted(
            p.relative_to(self.study).as_posix() for p in self.study.glob(pattern) if p.is_file()
        )
        if not paths:
            raise FileNotFoundError(f"Required workflow artifact family is empty: {pattern}")
        return paths

    def native(self, script: Path, *args: str | Path) -> None:
        """Run a registered Python entry point, forwarding numerical failures to the caller."""
        if not script.is_file():
            raise FileNotFoundError(f"Missing registered worker: {script}")
        env = os.environ.copy()
        inherited = env.get("PYTHONPATH")
        # The reference registry pins pandas, NumPy, wavelets and the numerical
        # model stack together. The market CLI imports pandas before the old
        # model bootstrap, so establish that same environment in the parent.
        reference, models, deps_override = external_roots()
        env["BTC_MBT_REFERENCE_ROOT"] = str(reference)
        env["BTC_MBT_MODEL_ROOT"] = str(models)
        dependencies = deps_override or reference / ".deps"
        if deps_override and not dependencies.is_dir():
            raise FileNotFoundError(f"BTC_MBT_DEPS does not exist: {dependencies}")
        if deps_override:
            env["BTC_MBT_DEPS"] = str(deps_override)
        extra = str(dependencies.resolve()) if dependencies.is_dir() else None
        package_search = [str(self.runtime / "src"), str(package_directory(self.project).parent)]
        # A migrated v1 snapshot has the original numeric workers but predates
        # the new activity modules. Its run marker pins the current checkout.
        marker = self.directory / "run.json"
        if marker.is_file() and read_json(marker).get("v1_source_sha256"):
            package_search.reverse()
        env["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                [
                    *package_search,
                    extra,
                    inherited,
                ],
            )
        )
        env.update(
            PYTHONUTF8="1",
            PYTHONDONTWRITEBYTECODE="1",
            BTC_MBT_ORDERED_WORKFLOW="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        env["NUMBA_CACHE_DIR"] = str(self.study / "numba_cache")
        subprocess.run(
            [sys.executable, "-B", "-u", "-X", "utf8", str(script), *map(str, args)],
            cwd=self.runtime,
            env=env,
            check=True,
        )

    def workflow_worker(self, relative: str) -> Path:
        """Resolve a versioned activity entry point for a fresh or migrated run."""
        path = Path(relative)
        if path.is_absolute() or path.drive or ".." in path.parts or path.suffix != ".py":
            raise ValueError(f"Invalid workflow worker path: {relative}")
        marker = self.directory / "run.json"
        migrated = marker.is_file() and read_json(marker).get("v1_source_sha256")
        package = package_directory(self.project) if migrated else self.runtime / "src/btc_mbt"
        return package / "workflows" / path

    def worker(self, script: str, *args: str) -> None:
        """Execute a study worker via its absolute filename, avoiding import-name collisions."""
        self.native(self.study / script, *args)
