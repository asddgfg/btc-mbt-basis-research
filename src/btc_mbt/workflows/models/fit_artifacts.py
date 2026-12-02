"""Locate and validate native forecast, proof and weight artifacts."""

import json
from pathlib import Path


def fold_outputs(factor: str, vintage: str) -> list[str]:
    """Return the forecast, estimation proof and network weights for one training fold."""
    base = f"upstream/dynamic_data/fits/1m/{factor}"
    return [
        f"{base}/{vintage}.parquet",
        f"{base}/{vintage}.json",
        f"{base}/weights/network_fits/{vintage}.npz",
    ]


def complete_fit(study: Path, factor: str, vintage: str) -> bool:
    """Identify the native commit written after that vintage's forecast and weights."""
    forecast, proof, weights = (study / name for name in fold_outputs(factor, vintage))
    if not all(path.is_file() and path.stat().st_size > 0 for path in (forecast, proof, weights)):
        return False
    try:
        metadata = json.loads(proof.read_text(encoding="utf8"))
    except (UnicodeError, ValueError):
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("fresh_run") == "20261125"
        and bool(metadata.get("network_parameters"))
        and "gaussian_variances" in metadata
    )
