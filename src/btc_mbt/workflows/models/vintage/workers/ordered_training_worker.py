"""Run one pinned native fit under an OS-owned lock held by the training process."""

import argparse
from pathlib import Path
import sys

from btc_mbt.workflows.models.universe import FACTORS, VINTAGES
from btc_mbt.workflows.models.fit_artifacts import complete_fit, fold_outputs
from btc_mbt.workflows.workspace import exclusive_run


def estimate(native_directory: Path, factor: str, vintage: str) -> None:
    """Recompute an unfinished fold and leave atomically released ownership on process exit."""
    study = native_directory.parent
    guard = native_directory / "fit_locks" / factor / vintage
    guard.mkdir(parents=True, exist_ok=True)
    with exclusive_run(guard):
        if complete_fit(study, factor, vintage):
            return
        # A valid-looking native receipt with missing weights or a truncated JSON
        # would otherwise skip the native fit or fail repeatedly while reading the flag.
        proof = study / fold_outputs(factor, vintage)[1]
        proof.unlink(missing_ok=True)
        sys.path.insert(0, str(native_directory))
        import fresh

        fresh.train(factor, [vintage])


def main() -> None:
    """Pass a single deployment month to the registered native estimator."""
    parser = argparse.ArgumentParser()
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("--method", required=True, choices=FACTORS)
    parser.add_argument("--months", required=True, choices=VINTAGES)
    args = parser.parse_args()
    estimate(args.native_directory.resolve(), args.method, args.months)


if __name__ == "__main__":
    main()
