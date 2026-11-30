"""Regression checks for per-window three-node roundtrip processing."""
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qcs_analyzer.qcs_kernal import qcs_kernal_sep_readonly


class ThreeNodeReadonlyTests(unittest.TestCase):
    def test_each_window_fits_both_roundtrips_and_distinct_references(self):
        photons = 50_000_000_000 + np.arange(40, dtype=np.int64) * 100_000_000_000
        refs = np.arange(81, dtype=np.int64) * 50_000_000_000

        def stream(parts):
            times = np.concatenate([t for t, channel in parts])
            channels = np.concatenate([np.full(len(t), channel) for t, channel in parts])
            order = np.argsort(times)
            return times[order], channels[order]

        t1, c1 = stream([(photons, 1), (photons + 100, 2),
                         (photons + 200, 4), (refs, 3)])
        t2, c2 = stream([(photons + 300, 6), (refs + 10, 7)])
        t3, c3 = stream([(photons + 400, 11), (refs + 20, 12)])

        # Use the real coincidence histogram and a deterministic peak picker
        # to isolate acquisition routing from nonlinear fit convergence.
        def fit(results, **kwargs):
            return {"center": kwargs["parameters"]["center"]}

        try:
            with patch("qcs_analyzer.qcs_kernal.fit_g2", side_effect=fit) as fits:
                with patch("matplotlib.pyplot.show"):
                    result = qcs_kernal_sep_readonly(
                        t1, c1, t2, c2, t3, c3,
                        Ta_s_init=1, Ta_s_max=1, Ta_rt_s_max=1,
                        Ta_ref_s=1, tau_span_ps_init=2000, time_bin_ps_init=10,
                    )
            self.assertEqual(fits.call_count, 12)
            self.assertEqual(len(result["center"]), 2)
            for key, target in (("tau1", 300), ("tau2", 400),
                                ("tau1_rt", 100), ("tau2_rt", 200)):
                np.testing.assert_allclose(result[key], target, atol=10, rtol=0)
            np.testing.assert_allclose(result["tau1_ref"], 10)
            np.testing.assert_allclose(result["tau2_ref"], 20)
            np.testing.assert_array_equal(
                result["epsilon1"], result["tau1"] - result["tau1_rt"] / 2
            )
            np.testing.assert_array_equal(
                result["epsilon2"], result["tau2"] - result["tau2_rt"] / 2
            )
            for key in ("figure1", "figure2", "figure3"):
                result[key].canvas.draw()
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
