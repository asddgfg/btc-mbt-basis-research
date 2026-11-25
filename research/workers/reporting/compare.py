"""Compatibility entry point for the registered November 2026 monthly report."""

import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
OUTPUTS = RUN.parents[1] / "outputs"
if (OUTPUTS / "btc_mbt_project/src/btc_mbt").is_dir():
    sys.path.insert(0, str(OUTPUTS / "btc_mbt_project/src"))

from btc_mbt.reporting.monthly import reconcile


def main():
    """Use the native run paths while preserving filenames consumed by the workbook."""
    report = reconcile(
        RUN,
        OUTPUTS,
        OUTPUTS / "btc_mbt_full_rerun_20261125",
        json_destination=RUN / "comparison.json",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
