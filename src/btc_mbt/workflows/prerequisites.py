"""Diagnose the external sources and native libraries used by the registered replay."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from btc_mbt.utils.artifacts import read_json

SOURCE_FILES = (
    "config.active.json",
    "config.json",
    "experiments/hmm_ohlcv/research_config.json",
    "experiments/hmm_validation_models.py",
    "experiments/hmm_edge/build_edge_features.py",
    "experiments/hmm_edge/vendor/bidask/edge.py",
    "experiments/hmm_edge/vendor/bidask/edge_rolling.py",
    "experiments/liquidity_methods/hmm_adapter.py",
    "experiments/liquidity_methods/robust_equilibrium.py",
    "experiments/liquidity_methods/inputs/unfixed_source/estimators.py",
    "experiments/liquidity_methods/inputs/unfixed_source/features.py",
    "results/replays/actual_20261111_performance/source/one_minute/models/features.py",
)


def external_roots() -> tuple[Path, Path, Path | None]:
    """Resolve caller-supplied historical sources before changing a worker's directory."""
    reference = os.environ.get("BTC_MBT_REFERENCE_ROOT")
    models = os.environ.get("BTC_MBT_MODEL_ROOT")
    if not reference or not models:
        raise ValueError(
            "Set BTC_MBT_REFERENCE_ROOT to the research tree containing config.active.json "
            "and BTC_MBT_MODEL_ROOT to the tree containing paper06_kalmannet/."
        )
    extra = os.environ.get("BTC_MBT_DEPS")
    return (
        Path(reference).expanduser().resolve(),
        Path(models).expanduser().resolve(),
        Path(extra).expanduser().resolve() if extra else None,
    )


def _reference_errors(source: Path, model_work: Path) -> list[str]:
    """Resolve the registry exactly as the liquidity and Kalman workers do."""
    required = [source / name for name in SOURCE_FILES]
    required.extend(
        model_work / "paper06_kalmannet" / name
        for name in ("classical.py", "model.py", "gain_net.py")
    )
    registry = source / "config.active.json"
    errors = []
    if registry.is_file():
        try:
            config = read_json(registry)
            components = Path(config["research_root"])
            if not components.is_absolute():
                raise ValueError("research_root must contain the registered absolute directory")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            errors.append(f"Invalid original research registry {registry}: {exc}")
        else:
            required.append(components / "config.json")
            deployer = components.parent / "by_deployment_20261117"
            required.extend(
                deployer / name
                for name in ("runtime.py", "common.py", "selected_strategy/features.py")
            )
            required.append(
                components.parent / "exit_full_replay_20261115/hmm_sections/results/protocol.json"
            )
    errors.extend(f"Missing reference file: {path}" for path in required if not path.is_file())
    return errors


_IMPORT_CHECK = """
import importlib
import json
from pathlib import Path
import sys

source, model, extra = (Path(x) if x else None for x in sys.argv[1:])
paths = [extra or source / ".deps", source, source / "experiments/liquidity_methods", model]
sys.path[:0] = [str(path) for path in paths]
sys.modules.setdefault("coverage", None)
errors = []
# Import the same native-facing modules as the real workers to catch DLL/ABI
# mismatches that a metadata check or find_spec would miss. gain_net selects
# its own registered CPU JAX dependencies; no training or orders run here.
for module in ("numpy", "pandas", "pyarrow.parquet", "numba", "pywt", "scipy.optimize",
               "threadpoolctl", "experiments.hmm_validation_models",
               "robust_equilibrium", "model", "classical", "gain_net"):
    try:
        loaded = importlib.import_module(module)
        if module in ("model", "classical", "gain_net"):
            if Path(loaded.__file__).resolve() != (model / (module + ".py")).resolve():
                raise ImportError("module shadowed at " + str(loaded.__file__))
    except Exception as exc:
        errors.append(f"{module}: {type(exc).__name__}: {exc}")
print(json.dumps(errors, ensure_ascii=True))
"""


def _probe_libraries(source: Path, model_work: Path, extra: Path | None) -> list[str]:
    """Check compiled libraries in an isolated process without changing caller imports."""
    with TemporaryDirectory(prefix="btc-native-imports-") as cache:
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NUMBA_CACHE_DIR": cache,
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
        }
        args = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-c",
            _IMPORT_CHECK,
            str(source),
            str(model_work / "paper06_kalmannet"),
            str(extra) if extra is not None else "",
        ]
        try:
            result = subprocess.run(
                args,
                cwd=cache,
                env=env,
                capture_output=True,
                check=False,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [f"Native dependency check could not run with {sys.executable}: {exc}"]
        if result.returncode != 0:
            return [f"Native imports failed with {sys.executable}: {result.stderr.strip()[-800:]}"]
        return json.loads(result.stdout.strip().splitlines()[-1])


def check_native_environment() -> None:
    """Fail before an expensive stage if this Windows host cannot use its registered models."""
    if sys.platform != "win32":
        raise ValueError(
            "Full historical replay requires Windows (native workers use msvcrt locks)."
        )
    source, models, extra = external_roots()
    errors = _reference_errors(source, models)
    if extra is not None and not extra.is_dir():
        errors.append(f"BTC_MBT_DEPS is not a directory: {extra}")
    if not errors:
        errors.extend(_probe_libraries(source, models, extra))
    if errors:
        details = "\n".join(f"  - {item}" for item in errors)
        raise ValueError(
            f"Full replay requires the registered Windows research sources and dependencies:\n{details}"
        )
