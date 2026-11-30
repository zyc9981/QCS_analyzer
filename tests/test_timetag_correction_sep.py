"""Parity checks for separate-stream clock correction."""

import unittest

import numpy as np

from qcs_analyzer import (
    timetag_correction, timetag_correction_sep, timetag_correction_sep_short,
)


class TimetagCorrectionSepTests(unittest.TestCase):
    def setUp(self):
        self.t1_ps = np.array([0, 100, 200, 400, 500, 600, 800, 900, 1100, 1250])
        self.ch1 = np.array([1, 3, 1, 1, 3, 1, 1, 3, 1, 1])
        self.t2_ps = np.array([0, 150, 300, 560, 700, 990, 1200])
        self.ch2 = np.array([5, 7, 5, 7, 5, 7, 5])

    def test_modes_match_existing_combined_correction(self):
        combined_times = np.concatenate((self.t1_ps, self.t2_ps))
        combined_channels = np.concatenate((self.ch1, self.ch2))
        for mode in ("first", "per_trigger", "linear_fit", "global"):
            with self.subTest(mode=mode):
                old_times, old_channels, old_details = timetag_correction(
                    combined_times,
                    combined_channels,
                    ch_qutag=3,
                    correction_mode=mode,
                    return_parameters=True,
                )
                t1, ch1, t2, ch2, details = timetag_correction_sep(
                    self.t1_ps,
                    self.ch1,
                    self.t2_ps,
                    self.ch2,
                    correction_mode=mode,
                    return_parameters=True,
                )
                first_stream = old_channels <= 4
                np.testing.assert_allclose(t1, old_times[first_stream])
                np.testing.assert_array_equal(ch1, old_channels[first_stream])
                np.testing.assert_allclose(t2, old_times[~first_stream])
                np.testing.assert_array_equal(ch2, old_channels[~first_stream])
                self.assertEqual(
                    details["events_removed_outside_shared_interval"],
                    old_details["events_removed_outside_shared_interval"],
                )
                self.assertEqual(details["shared_duration_ps"], old_details["shared_duration_ps"])

        np.testing.assert_array_equal(
            self.t1_ps, [0, 100, 200, 400, 500, 600, 800, 900, 1100, 1250]
        )
        np.testing.assert_array_equal(self.t2_ps, [0, 150, 300, 560, 700, 990, 1200])

    def test_last_keeps_events_between_matched_reference_endpoints(self):
        for n1, n2 in ((100, 99), (99, 100)):
            with self.subTest(n1=n1, n2=n2):
                ref1 = 100 + 10_000_000 * np.arange(n1)
                ref2 = 200 + 10_000_001 * np.arange(n2)
                start1, start2 = ref1[n1 - 99], ref2[n2 - 99]
                t1, ch1, t2, ch2, details = timetag_correction_sep(
                    np.r_[50, ref1, start1 + 50, ref1[-1] + 50],
                    np.r_[1, np.full(n1, 3), 1, 1],
                    np.r_[70, ref2, start2 + 70, ref2[-1] + 70],
                    np.r_[6, np.full(n2, 7), 6, 6],
                    correction_mode="last",
                    return_parameters=True,
                )

                np.testing.assert_array_equal(t1[ch1 == 3], ref1[-99:] - start1)
                np.testing.assert_array_equal(t2[ch2 == 7], ref2[-99:] - start2)
                np.testing.assert_array_equal(t1[ch1 == 1], [50])
                np.testing.assert_array_equal(t2[ch2 == 6], [70])
                self.assertEqual(details["qutag_trigger_skip_count"], n1 - 99)
                self.assertEqual(details["hydraharp_trigger_skip_count"], n2 - 99)
                self.assertEqual(details["events_removed_outside_shared_interval"], 5)

    def test_mismatched_stream_lengths_raise(self):
        with self.assertRaisesRegex(ValueError, "match its channel array"):
            timetag_correction_sep(self.t1_ps, self.ch1[:-1], self.t2_ps, self.ch2)

    def test_short_matches_three_tails_with_integer_origins(self):
        streams = []
        for count, channel, origin, period in (
            (7, 3, 10**17, 10**12),
            (10, 7, 2 * 10**17, 10**12 + 10),
            (12, 12, 3 * 10**17, 10**12 - 10),
        ):
            refs = origin + np.arange(count, dtype=np.int64) * period
            times = np.r_[origin - 10, refs, refs[-2] + 100, refs[-1] + 100]
            channels = np.r_[channel - 1, np.full(count, channel), channel - 1, channel - 1]
            streams.append((times[::-1], channels[::-1], refs))
        a, b, c = streams
        result = timetag_correction_sep_short(
            a[0], a[1], b[0], b[1], t3_ps=c[0], ch3=c[1],
            time_start_s=2, return_parameters=True,
        )
        for i, (times, channels, refs) in enumerate(streams):
            first, last = refs[-5], refs[-1]
            keep = (times >= first) & (times <= last)
            np.testing.assert_array_equal(result[2 * i], times[keep] - first)
            np.testing.assert_array_equal(result[2 * i + 1], channels[keep])
            self.assertEqual(np.count_nonzero(result[2 * i + 1] == (3, 7, 12)[i]), 5)
        self.assertEqual(result[-1]["paired_trigger_count"], 5)
        self.assertEqual(result[-1]["node2_trigger_skip_count"], 7)
        self.assertEqual(result[-1]["time_scale"], 1)

    def test_short_rejects_incomplete_or_insufficient_node2(self):
        with self.assertRaisesRegex(ValueError, "both t3_ps and ch3"):
            timetag_correction_sep_short(
                self.t1_ps, self.ch1, self.t2_ps, self.ch2, t3_ps=[0],
                time_start_s=0,
            )
        with self.assertRaisesRegex(ValueError, "Node 2 has 1 reference pulses"):
            timetag_correction_sep_short(
                self.t1_ps, self.ch1, self.t2_ps, self.ch2, t3_ps=[0], ch3=[12],
                time_start_s=0,
            )

    def test_short_two_stream_results_match_last_mode(self):
        expected = timetag_correction_sep(
            self.t1_ps, self.ch1, self.t2_ps, self.ch2, correction_mode="last",
        )
        result = timetag_correction_sep_short(
            self.t1_ps, self.ch1, self.t2_ps, self.ch2, time_start_s=0,
        )
        self.assertEqual(len(result), 4)
        for actual, target in zip(result, expected):
            np.testing.assert_array_equal(actual, target)


if __name__ == "__main__":
    unittest.main()
