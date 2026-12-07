"""Independent numerical checks of the revised processing contracts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import mne
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from revision_dsp import (bandpower, coefficients, context_filter,
                          fir_overlap_add_zero_phase, notch_coefficients,
                          stateful_causal, strict_filter)


class FilteringTests(unittest.TestCase):
    def test_true_record_edge_policies_reverse_consistently(self):
        from evaluate_revision_edges import policies
        x=np.random.default_rng(5).normal(size=40*200)
        beginning=policies(x,200,None,"record_start")
        reversed_end=policies(x[::-1],200,None,"record_end")
        for first,last in zip(beginning,reversed_end):
            np.testing.assert_allclose(first,last[::-1],atol=1e-12,rtol=0)
            self.assertEqual(len(first),4*200)

    def test_library_floor_is_error_not_causal_switch(self):
        x = np.arange(607, dtype=float)
        with self.assertRaises(ValueError):
            strict_filter(x[:606], 200)
        self.assertEqual(strict_filter(x, 200).shape, x.shape)

    def test_overlap_add_matches_two_pass_reference_including_record_edges(self):
        rng = np.random.default_rng(42)
        for taps in [52, 101, 202, 402]:
            b = coefficients(256, taps)
            x = rng.normal(size=4097)
            expected = signal.filtfilt(b, [1], x, padtype="odd", padlen=3 * taps)
            actual = fir_overlap_add_zero_phase(x, b)
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)

    def test_causal_state_preserved_across_irregular_last_block(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=1007)
        b = coefficients(256)
        for block in [1, 17, 256, 1000]:
            np.testing.assert_allclose(stateful_causal(x, b, block),
                                       signal.lfilter(b, [1], x), atol=2e-12, rtol=2e-12)

    def test_real_context_handles_both_actual_record_boundaries(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=4097)
        # A finite two-pass FIR kernel is exact once context exceeds taps-1.
        np.testing.assert_allclose(context_filter(x, 200, 1, 2), strict_filter(x, 200),
                                   atol=2e-12, rtol=2e-12)

    def test_notch_is_omitted_at_or_above_nyquist(self):
        self.assertIsNone(notch_coefficients(100, 50))
        self.assertIsNone(notch_coefficients(100, 60))
        self.assertIsNotNone(notch_coefficients(256, 60))

    def test_mne_api_coefficient_and_padding_controls_match_reference(self):
        x = np.random.default_rng(12).normal(size=4096)
        b = coefficients(256)
        actual = mne.filter.filter_data(x,256,.5,30,method="iir",
                    iir_params=dict(b=b,a=np.array([1.]),padlen=606),phase="zero",
                    pad="reflect_limited",verbose="ERROR")
        np.testing.assert_allclose(actual,strict_filter(x,256),atol=2e-12,rtol=2e-12)

    def test_bandpower_normalization_and_known_tone(self):
        fs = 200
        x = np.sin(2 * np.pi * 10 * np.arange(2000) / fs)
        powers = bandpower(x, fs)
        self.assertAlmostEqual(powers.sum(), 1, places=12)
        self.assertGreater(powers[2], 0.999)


if __name__ == "__main__":
    unittest.main()
