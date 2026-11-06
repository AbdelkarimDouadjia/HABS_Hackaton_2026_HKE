"""Calibration, artifact rejection, and label-free feature extraction checks."""
import unittest
import numpy as np
from clean_signals import (CALIBRATION_V, CALIBRATION_KOHM, CAL_COLS, E_COLS, G_COLS,
                           conductance, eda_trial, eeg_trial, epoch)


class CleanChecks(unittest.TestCase):
    def test_fixed_duration_avoids_bankers_rounding_welch_change(self):
        signal=np.zeros((2,150000))
        for start in (523.498,503.694):
            self.assertEqual(round((start+10)*250)-round(start*250),2499)
            self.assertEqual(epoch(signal,start,250).shape,(2,2500))

    def test_organizer_calibration_knots_and_clamping(self):
        np.testing.assert_allclose(conductance(CALIBRATION_V * 1e6), 1000 / CALIBRATION_KOHM)
        np.testing.assert_allclose(conductance([-3e6, 3e6]), [1., 40.])

    def test_out_of_range_and_flat_sensor_are_missing(self):
        for voltage in [np.full(12000, -2.147e6), np.full(12000, -1.9e6)]:
            a, b, quality, audit = eda_trial(voltage, 1000)
            self.assertEqual(quality, 0)
            self.assertTrue(np.isnan(a).all() and np.isnan(b).all())

    def test_calibrated_response_is_finite_and_delayed(self):
        t = np.arange(12000) / 1000
        x = -1.9e6 + 100 * np.sin(2 * np.pi * .7 * t) + 10000 / (1 + np.exp(-(t - 7)))
        old, new, quality, audit = eda_trial(x, 1000)
        self.assertEqual(quality, 1)
        self.assertEqual(len(new), len(G_COLS))
        self.assertTrue(np.isfinite(old).all() and np.isfinite(new).all())
        self.assertGreater(new[G_COLS.index('eda_late_change')], 0)

    def test_alpha_and_artifact_quality(self):
        time = np.arange(2500) / 250
        names = ['F3','F4','C3','C4','P3','P4','O1','O2']
        signal = np.array([10*np.sin(2*np.pi*10*time + phase) for phase in np.arange(8) * .8])
        values, quality = eeg_trial(signal, names, 250)
        self.assertEqual(len(values),len(E_COLS))
        self.assertGreater(values[E_COLS.index('clean_0_2_relative')], values[E_COLS.index('clean_0_1_relative')])
        bad = signal.copy(); bad[:, 750:1000] += 500*np.sin(2*np.pi*15*time[750:1000])
        _, bad_quality = eeg_trial(bad, names, 250)
        self.assertLess(bad_quality, quality)
        missing, q = eeg_trial(np.zeros_like(signal), names, 250)
        self.assertEqual(q,0)
        self.assertTrue(np.isnan(missing).all())


if __name__ == '__main__':
    unittest.main()
