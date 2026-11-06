import unittest
import numpy as np
import resting_reference_features as model
from fast_alignment import normalize


class RestingReferenceTest(unittest.TestCase):
    def test_stable_pupil_and_outside_window_invariance(self):
        times = np.arange(3000) / 200
        eyes = np.full((2, len(times)), 4.)
        before = model.pupil_level(times, eyes, 2., 10.)
        self.assertEqual(before, (4., 1.))
        eyes[:, times >= 12] = 9.
        eyes[:, times < 2] = 1.
        self.assertEqual(model.pupil_level(times, eyes, 2., 10.), before)
        eyes[1] = 0.
        self.assertEqual(model.pupil_level(times, eyes, 2., 10.), (4., .5))
        eyes[:] = 0.
        level, quality = model.pupil_level(times, eyes, 2., 10.)
        self.assertTrue(np.isnan(level))
        self.assertEqual(quality, 0.)

    def test_constant_reference_cancels_under_within_person_alignment(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(100, 4))
        people = np.repeat(np.arange(5), 20)
        reference = rng.normal(size=(5, 4))
        np.testing.assert_allclose(normalize(x - reference[people], people), normalize(x, people), rtol=0, atol=1e-12)

    def test_conductance_domain_and_missing_reference_retention(self):
        low, high = model.old.old_eeg.CALIBRATION_V[[0, -1]]
        signal = np.linspace(low + .4 * (high - low), low + .6 * (high - low), 10000) * 1e6
        level, quality = model.eda_level(signal, 1000)
        self.assertTrue(np.isfinite(level))
        self.assertEqual(quality, 1.)
        signal[:] = (high + 1) * 1e6
        self.assertTrue(np.isnan(model.eda_level(signal, 1000)[0]))
        rows = [{**dict.fromkeys(model.LEVELS, np.nan), **dict.fromkeys(model.QUALITY, 0.)} for _ in range(2)]
        rows[0][model.EEG[0]] = 3.
        result = model.aggregate(rows)
        self.assertEqual(len([k for k in result if k in model.LEVELS]), 69)
        self.assertEqual(result[model.EEG[0]], 3.)
        self.assertTrue(np.isnan(result['heart_rate']))


if __name__ == '__main__':
    unittest.main()
