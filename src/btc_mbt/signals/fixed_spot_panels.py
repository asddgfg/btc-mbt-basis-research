"""Precalibrated upper-tail features for the registered fixed-spot futures study."""
from pathlib import Path

import pandas as pd

from btc_mbt.utils.artifacts import read_json, sha256_file

FACTORS = ("Roll_original", "Roll_log", "CS", "AR", "OHL", "CHL", "CHLO", "OHLC", "EDGE")
MODELS = ("ols", "classical", "learned")
METHODS = ("full", "spread10", "twap10")
HURDLES = (0, 1, 2)
OPTIONAL = {
    "wavelet": ("haar4", "haar1", "db2_1", "sym4_1", "coif1_1", "bior22_1", "db2_2"),
    "scale": ("rolling", "ddivf", "rolling_centered", "ddivf_centered"),
    "hmm": ("A", "B", "C", "V3", "VE3", "VEA3", "VEA2"),
}
FEATURE_KEYS = ("factor", "model", "wave", "scale", "hmm")
POLICY_KEYS = (*FEATURE_KEYS, "extra_bp", "sizing", "initial_btc", "unlimited_funding", "deployment")


def read_mask_panel(path, fields, year):
    """Validate the original deploy clock and boolean upper alarms before joining the CME tape."""
    frame = pd.read_parquet(path)
    if "available_at" not in frame and frame.index.name == "available_at":
        frame = frame.reset_index()
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True).dt.tz_localize(None)
    dates = pd.to_datetime(frame.get("date", frame.available_at))
    if dates.isna().any() or not dates.dt.year.eq(year).all():
        raise ValueError(f"{path.name} contains dates outside {year}")
    if "role" in frame and not frame.role.eq("deploy").all():
        raise ValueError(f"{path.name} contains training or calibration signals")
    expected = set(range(3, 13) if year == 2025 else range(1, 12))
    if year == 2025 and set(dates.dt.month) != expected:
        raise ValueError("Development alarms must cover March through December 2025")
    if year == 2026 and (set(dates.dt.month) != expected or frame.available_at.max() != pd.Timestamp("2026-11-20 21:00")):
        raise ValueError("The registered forward sample must cover January through November 20, 2026")
    frame = frame.set_index("available_at", verify_integrity=True)
    mask = frame[list(fields)]
    if not mask.index.is_monotonic_increasing or mask.index.hasnans or mask.isna().any().any():
        raise ValueError(f"Missing or unordered signal minute in {path.name}")
    if not all(pd.api.types.is_bool_dtype(mask[c]) for c in fields):
        raise ValueError(f"Expected a Boolean signal per candidate in {path.name}")
    return mask


class DevelopmentPanels:
    """Resolve panels only for the winning upstream recipe; preserve same-clock controls."""

    def __init__(self, roots):
        self.roots = tuple(Path(root) for root in roots)
        self.receipts = {}
        self.clock = None

    def load(self, stage, config):
        """Use registered filenames; never infer a parent from the best archived P&L."""
        if stage == "core":
            filename = "core_upper.parquet"
            fields = [f"{factor}_{model}" for factor in FACTORS for model in MODELS]
        else:
            wave = config["wave"] if stage in {"scale", "hmm"} else None
            scale = config["scale"] if stage == "hmm" else None
            filename = f"{stage}_upper_{config['factor']}_{config['model']}_{wave or 'none'}_{scale or 'none'}.parquet"
            fields = ["unrestricted", "clock", "shared", *OPTIONAL[stage]]
        matches = [root / filename for root in self.roots if (root / filename).is_file()]
        if not matches:
            raise FileNotFoundError(f"Missing selected-parent development panel {filename}")
        digests = {sha256_file(path) for path in matches}
        if len(digests) != 1:
            raise ValueError(f"Conflicting copies of {filename}")
        self.receipts[filename] = digests.pop()
        frame = read_mask_panel(matches[0], fields, 2025)
        if self.clock is None:
            self.clock = frame.index
        elif not frame.index.equals(self.clock):
            raise ValueError("Candidate panels use different deployment clocks")
        return frame


def read_frozen_alarm(selection, path, receipt_path, producing_policy):
    """Verify the mask against its producing policy and the independently selected trading recipe."""
    proof = read_json(receipt_path)
    if proof["frozen_config_sha256"] != sha256_file(producing_policy) or proof["mask_sha256"] != sha256_file(path):
        raise ValueError("Published forward alarm or its frozen policy changed")
    producing = read_json(producing_policy)
    if any(producing[key] != selection[key] for key in POLICY_KEYS):
        raise ValueError("Forward alarm belongs to a different frozen recipe")
    alarm = read_mask_panel(path, ["alarm"], 2026).alarm
    if len(alarm) != proof["minutes"] or int(alarm.sum()) != proof["alarm_minutes"]:
        raise ValueError("Forward alarm receipt and deployment data differ")
    return alarm
