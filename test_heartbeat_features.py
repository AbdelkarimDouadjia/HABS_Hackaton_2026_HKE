import unittest
import numpy as np
from heartbeat_features import extract, detect_qrs, regress_cardiac_field, EEG_COLUMNS, FS, REGIONS


def fixture():
    fs = 1000
    t = np.arange(10000) / fs
    beats = np.arange(.6, 9.7, .85)
    c = sum(np.exp(-.5 * ((t - beat) / .012) ** 2) for beat in beats)
    c += .2 * sum(np.exp(-.5 * ((t - beat - .28) / .05) ** 2) for beat in beats)
    response = sum(np.exp(-.5 * ((t - beat - .35) / .045) ** 2) for beat in beats)
    names = sorted(set.union(*REGIONS))
    rng = np.random.default_rng(716)
    eeg = rng.normal(0, .3, (len(names), len(t)))
    for i, name in enumerate(names):
        if name in REGIONS[0]:
            eeg[i] += 3 * response + 7 * c
        elif name in REGIONS[1]:
            eeg[i] -= 2 * response
    return eeg, c, names, fs, beats


class HeartbeatChecks(unittest.TestCase):
    def test_anchor_accuracy_polarity_and_direct_projection(self):
        eeg, ecg, names, fs, beats = fixture()
        from scipy.signal import resample_poly
        c = resample_poly(ecg, 1, 4, padtype='line')
        peaks = detect_qrs(c)
        np.testing.assert_array_equal(peaks, detect_qrs(-c))
        self.assertLess(np.max(np.min(abs(peaks[:, None] / FS - beats), axis=1)), .02)
        x = np.stack([5 * c, -2 * c])
        residual = regress_cardiac_field(x, c)
        # The centered projection deliberately preserves each channel's DC level.
        self.assertLess(residual.std(axis=1).mean(), x.std(axis=1).mean() * .01)
        values, waves, _ = extract(eeg, ecg, names, fs, 10)
        self.assertGreaterEqual(values['hb_matched_beats'], 3)
        self.assertTrue(np.isfinite(waves).all())
        self.assertGreater(values['hb_clean_r0_w2'], values['hb_shift_r0_w2'] + .1)
        for r in range(3):
            for w in range(4):
                self.assertAlmostEqual(values[f'hb_difference_r{r}_w{w}'], values[f'hb_clean_r{r}_w{w}'] - values[f'hb_shift_r{r}_w{w}'])

    def test_truncate_before_filtering_and_reject_bad_inputs(self):
        eeg, ecg, names, fs, _ = fixture()
        a, wa, ca = extract(eeg, ecg, names, fs, 6)
        poisoned_eeg, poisoned_ecg = eeg.copy(), ecg.copy()
        poisoned_eeg[:, 6000:] = 1e12
        poisoned_ecg[6000:] = -1e12
        b, wb, cb = extract(poisoned_eeg, poisoned_ecg, names, fs, 6)
        np.testing.assert_equal(list(a.values()), list(b.values()))
        np.testing.assert_array_equal(wa, wb)
        np.testing.assert_array_equal(ca, cb)
        absent, _, _ = extract(eeg, np.zeros_like(ecg), names, fs, 10)
        self.assertTrue(all(np.isnan(absent[c]) for c in sum(EEG_COLUMNS.values(), [])))
        with self.assertRaises(ValueError):
            extract(eeg, ecg, names, 0, 10)

    def test_ecg_unit_scale_does_not_change_anchors_or_eeg_descriptors(self):
        eeg, ecg, names, fs, _ = fixture()
        a, wa, _ = extract(eeg, ecg, names, fs, 10)
        b, wb, _ = extract(eeg, ecg * 1000, names, fs, 10)
        np.testing.assert_allclose(wa, wb, rtol=0, atol=1e-10)
        for name in sum(EEG_COLUMNS.values(), []) + ['hb_matched_beats', 'hb_rr_median']:
            self.assertAlmostEqual(a[name], b[name], places=10)


if __name__ == '__main__':
    unittest.main()
