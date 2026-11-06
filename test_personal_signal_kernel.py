import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import personal_signal_kernel as m


class PersonalSignalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_psd_and_exact_missing_zero_rows(self):
        rng = np.random.default_rng(93)
        values = rng.normal(size=(24, 8))
        available = np.arange(24) % 5 != 0
        for kind in ['linear', 'rbf']:
            covariance = m.kernel(values, available, kind, 2.)
            self.assertGreater(np.linalg.eigvalsh(covariance).min(), -1e-10)
            np.testing.assert_array_equal(covariance[~available], 0.)
            np.testing.assert_allclose(np.diag(covariance)[available], 1., rtol=0, atol=1e-12)

    def test_projection_and_width_depend_on_training_not_other_validation_values(self):
        rng = np.random.default_rng(95)
        x, z = rng.normal(size=(64, 15)), rng.normal(size=(16, 15))
        p, q = np.repeat(np.arange(4), 16), np.repeat(np.arange(2), 8)
        a, b, aa, bb = m.features(x, z, p, q)
        altered = z.copy()
        altered[q == 1] *= 1e12
        c, d, cc, dd = m.features(x, altered, p, q)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b[q == 0], d[q == 0])
        self.assertEqual(m.width(a, p, aa), m.width(c, p, cc))

    def test_single_gaussian_matches_direct_conditioning(self):
        rng = np.random.default_rng(91)
        v = rng.normal(size=(15, 4))
        covariance = v @ v.T
        residual = rng.normal(size=10)
        profile = np.linspace(.5, 2, 15)
        expected = covariance[10:, :10] @ np.linalg.solve(covariance[:10, :10] + .7 * np.diag(profile[:10]), residual)
        actual = m.adjustment(covariance, residual, profile, [.7], [1.])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-10)

    def test_evidence_matches_independent_slogdet_and_solve(self):
        rng = np.random.default_rng(98)
        z = rng.normal(size=(12, 4))
        covariance = z @ z.T
        residual = rng.normal(size=12)
        matrix = covariance + .8 * np.eye(12)
        _, determinant = np.linalg.slogdet(matrix)
        expected = -.5 * (determinant + residual @ np.linalg.solve(matrix, residual) + 12 * np.log(2 * np.pi))
        self.assertAlmostEqual(m.log_evidence(covariance, residual, np.ones(12), [.8], [1.]), expected, places=11)

    def test_strength_shrinks_to_zero_for_zero_residual_and_detects_structured_signal(self):
        rng = np.random.default_rng(102)
        zero, structured = [], []
        for _ in range(30):
            vector = rng.choice([-1., 1.], size=20)
            kernel = np.outer(vector, vector)
            case = {'base': np.zeros((20, 20)), 'kernel': kernel, 'residual': np.zeros(20),
                'profile': np.ones(20), 'noise': [.1], 'weights': [1.]}
            zero.append(case)
            structured.append({**case, 'residual': 2. * vector * rng.normal() + rng.normal(size=20) * .1 ** .5})
        self.assertEqual(m.fit_strength(zero)[0], 0.)
        self.assertGreaterEqual(m.fit_strength(structured)[0], 1.)

    def test_zero_strength_exact_reference_and_only_own10_and_missing_fallback(self):
        rng = np.random.default_rng(101)
        frame = pd.DataFrame({'rating_arousal': rng.uniform(1, 9, size=16)})
        mean = np.full(16, 5.)
        v = rng.normal(size=(16, 4))
        k = m.kernel(v, np.ones(16, dtype=bool), 'linear')
        available = np.ones(16, dtype=bool)
        available[13:] = False
        reference = rng.uniform(1, 9, size=6)
        args = [frame, mean, np.eye(16) * .1, k, k, 0., 0., np.ones(16), [1.], [1.], reference, available]
        quality, actual = m.predict(*args)
        np.testing.assert_array_equal(quality, reference)
        np.testing.assert_array_equal(actual, reference)
        args[5:7] = [.25, 1.]
        quality, actual = m.predict(*args)
        hidden = frame.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        args[0] = hidden
        q2, a2 = m.predict(*args)
        np.testing.assert_array_equal(quality, q2)
        np.testing.assert_array_equal(actual, a2)
        np.testing.assert_array_equal(actual[3:], quality[3:])


if __name__ == '__main__':
    unittest.main()
