import unittest
import numpy as np
import scr_features as scr


def voltage(conductance):
    from clean_signals import CALIBRATION_KOHM, CALIBRATION_V
    return np.interp(1000 / conductance, CALIBRATION_KOHM[::-1], CALIBRATION_V[::-1]) * 1e6


class ScrChecks(unittest.TestCase):
    def test_decomposition_recovers_response_on_tonic_drift(self):
        t = np.arange(60) / 5
        impulse = np.maximum(t - 2, 0)
        response = np.exp(-impulse / 2) - np.exp(-impulse / .7)
        response[t < 2] = 0
        response /= response.max()
        y = 5 + .03 * t + response
        phasic, driver, tonic = scr.decompose(y)
        self.assertLess(np.sqrt(np.mean((y - phasic - tonic) ** 2)), .03)
        self.assertGreater(np.corrcoef(phasic, response)[0, 1], .99)
        self.assertLess(abs(t[np.argmax(driver)] - 2), .5)
        self.assertTrue((driver >= 0).all())

    def test_measured_boundaries_baseline_control_and_missing_baseline(self):
        fs = 100
        t = np.arange(1600) / fs
        c = 5 + .01 * t + .4 * np.sin(t * .7)
        raw = voltage(c)
        a = scr.features(raw, fs, 2, 8)
        later = raw.copy()
        later[1000:] = np.nan
        b = scr.features(later, fs, 2, 8)
        np.testing.assert_array_equal(list(a.values()), list(b.values()))
        changed = raw.copy()
        changed[200:1000] = voltage(c[200:1000] + .8)
        other = scr.features(changed, fs, 2, 8)
        np.testing.assert_array_equal([a[k] for k in scr.PRE], [other[k] for k in scr.PRE])
        self.assertGreater(other['scr_relative_mean'], a['scr_relative_mean'])
        absent = scr.features(raw, fs, 0, 8)
        self.assertEqual(absent['scr_baseline_quality'], 0)
        self.assertEqual(absent['scr_quality'], 1)
        self.assertTrue(np.isnan([absent[k] for k in scr.PRE + scr.RELATIVE]).all())
        self.assertEqual(scr.features(np.zeros(1600), fs, 2, 8)['scr_quality'], 0)


if __name__ == '__main__':
    unittest.main()
