"""Check the causal window and the discontinuity at an unpriced contract roll."""

import unittest
import numpy as np
import pandas as pd
import pywt

from btc_mbt.signals.wavelet import full_sym4


class WaveletTests(unittest.TestCase):
    """The frozen account must see exactly the detail observable at the signal minute."""

    def test_detail_matches_scalar_transform_and_resets_after_roll(self):
        """A new contract segment cannot borrow the preceding segment's observations."""
        n = 68
        frame = pd.DataFrame(
            {
                name: np.ones(n)
                for name in ("spot_close", "future_close", "liquidity_etf", "liquidity_futures")
            }
        )
        frame["joint_observed"] = True
        frame["signal_segment_id"] = np.repeat([1, 2], n // 2)
        series = pd.Series(np.cos(np.arange(n) / 3.0))
        got = full_sym4(frame, series)
        self.assertTrue(got.iloc[:15].isna().all())
        self.assertTrue(got.iloc[34:49].isna().all())
        for end in [15, 33, 49, 67]:
            low, high = pywt.dwt(series.iloc[end - 15 : end + 1], "sym4", mode="periodization")
            expected = pywt.idwt(np.zeros_like(low), high, "sym4", mode="periodization")[-1]
            self.assertAlmostEqual(got.iloc[end], expected, places=14)
