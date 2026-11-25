"""Causal Sym4 detail used by the registered lower-tail arbitrage policy."""

import numpy as np
import pandas as pd
import pywt

WINDOW = 16


def _window_details(values: np.ndarray) -> np.ndarray:
    """Recover the final detail observation from each finite 16-observation window."""
    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW)
    result = np.full(len(windows), np.nan)
    # Work in batches to bound memory for long uninterrupted contract segments.
    for begin in range(0, len(windows), 4096):
        batch = windows[begin : begin + 4096]
        valid = np.isfinite(batch).all(axis=1)
        if valid.any():
            coeffs = pywt.wavedec(batch[valid], "sym4", mode="periodization", level=1, axis=1)
            coeffs[0].fill(0)
            detail = pywt.waverec(coeffs, "sym4", mode="periodization", axis=1)
            result[begin + np.flatnonzero(valid)] = detail[:, WINDOW - 1]
    return result


def full_sym4(frame: pd.DataFrame, innovation: pd.Series) -> pd.Series:
    """Retain fit history for warm-up, starting a separate window for each signal segment."""
    fields = ["spot_close", "future_close", "liquidity_etf", "liquidity_futures"]
    observed = frame.joint_observed & np.isfinite(frame[fields]).all(axis=1)
    out = pd.Series(np.nan, index=frame.index)
    for indices in frame[observed].groupby("signal_segment_id", sort=False).groups.values():
        if len(indices) >= WINDOW:
            out.loc[indices[WINDOW - 1 :]] = _window_details(innovation.loc[indices].to_numpy())
    return out
