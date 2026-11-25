"""Local entry point for a source checkout, including a newly extracted release."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from btc_mbt.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
