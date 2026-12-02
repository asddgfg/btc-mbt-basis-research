"""Explicit inputs for a frozen forward replay; fitting and ranking are excluded."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Forward:
    market: object
    selection_path: Path
    alarm_path: Path
    receipt_path: Path
    producing_policy: Path
    output: Path
    replay: object
    config: dict | None = None
    alarm: object = None
