import unittest
import warnings
import numpy as np
import spectral_features as study


def spectrum(centre=10):
    f = study.FREQUENCIES
    return 10 ** (2 - 1.5 * np.log10(f) + .65 * np.exp(-.5 * ((f - centre) / 1.) ** 2))


class SpectralChecks(unittest.TestCase):
    def test_known_background_peak_and_amplitude_units(self):
        p, q = study.parameterize(spectrum())
        scaled, _ = study.parameterize(spectrum() * 100)
        self.assertAlmostEqual(p[1], 1.5, delta=.1)
        self.assertAlmostEqual(p[5], 10, delta=.5)
        self.assertGreater(q[0], .99)
        self.assertAlmostEqual(scaled[0] - p[0], 2, delta=.01)
        np.testing.assert_allclose(scaled[1:], p[1:], atol=.01, equal_nan=True)
        bad, _ = study.parameterize(np.zeros_like(spectrum()))
        self.assertTrue(np.isnan(bad).all())

    def test_measured_boundary_channel_offsets_and_missing_eeg(self):
        rng = np.random.default_rng(761)
        names = sorted(set.union(*study.REGIONS))
        fs = 1000
        t = np.arange(8000) / fs
        phases = rng.uniform(0, 2 * np.pi, size=(len(names), 1))
        x = 5 * np.sin(2 * np.pi * 10 * t + phases) + rng.normal(size=(len(names), len(t)))
        a, q = study.regional_spectra(x, names, fs, 6)
        altered = x.copy()
        altered[:, 6000:] = 1e8
        b, r = study.regional_spectra(altered, names, fs, 6)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(q, r)
        shifted, _ = study.regional_spectra(x + rng.uniform(-1000, 1000, size=(len(names), 1)), names, fs, 6)
        np.testing.assert_allclose(a, shifted, rtol=1e-9, atol=1e-9)
        self.assertTrue((q > .9).all())
        for row in a:
            self.assertAlmostEqual(study.FREQUENCIES[np.argmax(row)], 10, delta=.5)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            missing, quality = study.regional_spectra(np.full_like(x, np.nan), names, fs, 6)
        self.assertTrue(np.isnan(missing).all())
        np.testing.assert_array_equal(quality, np.zeros(3))

    def test_fold_local_peak_selection_and_relative_power_scale_invariance(self):
        powers = np.tile(spectrum(9)[None, None, :], (2, 3, 1))
        centres, found = study.individual_alpha(powers)
        self.assertTrue(found.all())
        np.testing.assert_allclose(centres, 9, atol=.2)
        other, _ = study.individual_alpha(np.tile(spectrum(12)[None, None, :], (2, 3, 1)))
        np.testing.assert_allclose(other, 12, atol=.2)
        p, _ = study.parameterize(spectrum(9))
        parameters = np.tile(p, (2, 3, 1))
        fixed = study.alpha_features(powers, parameters, np.full(3, 10.))
        np.testing.assert_array_equal(fixed[:, :, :2], fixed[:, :, 2:])
        aligned = study.alpha_features(powers, parameters, centres)
        scaled_params = parameters.copy()
        scaled_params[:, :, 0] += 2
        scaled = study.alpha_features(powers * 100, scaled_params, centres)
        np.testing.assert_allclose(scaled[:, :, [0, 2]] - aligned[:, :, [0, 2]], 2, atol=1e-10)
        np.testing.assert_allclose(scaled[:, :, [1, 3]], aligned[:, :, [1, 3]], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
