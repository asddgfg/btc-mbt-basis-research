"""Compatibility exports for scripts that historically imported the local fees module."""

from pathlib import Path
from importlib.util import find_spec
import sys

if find_spec("btc_mbt") is None:
    project_src = Path(__file__).resolve().parents[2] / "outputs/btc_mbt_project/src"
    if (project_src / "btc_mbt/accounting/fees.py").is_file():
        sys.path.insert(0, str(project_src))

from btc_mbt.accounting.fees import (
    DAY_NS,
    END,
    FEB_2025,
    SOURCES,
    SPOT_BPS,
    SPOT_THRESHOLDS,
    START,
    Fees,
    _ns,
    pd,
)

__all__ = [
    "DAY_NS",
    "END",
    "FEB_2025",
    "SOURCES",
    "SPOT_BPS",
    "SPOT_THRESHOLDS",
    "START",
    "Fees",
    "_ns",
    "pd",
]
