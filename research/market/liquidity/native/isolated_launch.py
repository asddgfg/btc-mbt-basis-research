"""Run the unmodified scientific entry point with compiled caches inside the new project."""

import importlib.util
import inspect
import os
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def isolate():
    """Set up the study-local compiler cache before loading the original numerical runtime."""
    from preflight import HERE, deployer

    original = deployer / "runtime.py"
    local_cache = HERE / "cache"
    os.environ["NUMBA_CACHE_DIR"] = str(local_cache)
    registered = sys.modules.get("runtime")
    if registered is None:
        spec = importlib.util.spec_from_file_location("runtime", original)
        registered = importlib.util.module_from_spec(spec)
        sys.modules["runtime"] = registered
        spec.loader.exec_module(registered)
    if Path(registered.__file__).resolve() != original.resolve():
        raise RuntimeError("Another module is registered as runtime.")
    if not getattr(registered, "_project_cache_installed", False):
        old = "os.environ['NUMBA_CACHE_DIR']=str(HERE/'runtime_cache')"
        source = inspect.getsource(registered.install)
        assert source.count(old) == 1
        namespace = dict(registered.__dict__, project_cache=str(local_cache))
        exec(
            compile(
                source.replace(old, "os.environ['NUMBA_CACHE_DIR']=project_cache"),
                str(original) + "::local_cache",
                "exec",
            ),
            namespace,
        )
        registered.install = namespace["install"]
        registered._project_cache_installed = True
    if "numba" in sys.modules:
        sys.modules["numba"].config.reload_config()
    return local_cache


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python isolated_launch.py SCRIPT.py [ARG ...]")
    dest = Path(sys.argv[1]).resolve()
    isolate()
    sys.argv = [str(dest), *sys.argv[2:]]
    sys.path.insert(0, str(dest.parent))
    runpy.run_path(str(dest), run_name="__main__")
