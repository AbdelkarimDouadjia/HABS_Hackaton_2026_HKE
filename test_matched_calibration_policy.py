import unittest
import numpy as np
import pandas as pd
import matched_calibration_policy as policy


class MatchedPolicyTest(unittest.TestCase):
    def test_risk_decreases_match_direct_gaussian_conditioning(self):
        covariance = np.array([[2., .5], [.5, 1.]])
        states = np.repeat(covariance[None], 2, axis=0)
        design = np.eye(2)
        temperature, weights = np.array([.5, 2.]), np.array([.3, .7])
        profile = np.array([1., 4.])
        for criterion in ['mse', 'mae']:
            result = policy.gains(states, design, design, temperature, weights, profile, profile, criterion)
            expected = []
            for row, noise in zip(design, profile):
                changes = []
                for matrix, t in zip(states, temperature):
                    after = policy.original.posterior_update(matrix, row, t * noise)
                    before_var = np.diag(matrix) + t * profile
                    after_var = np.diag(after) + t * profile
                    transform = np.sqrt if criterion == 'mae' else lambda x: x
                    changes.append(np.mean(transform(before_var) - transform(after_var)))
                expected.append(weights @ changes)
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    def test_label_blinding_ten_budget_and_fixed_query_disjointness(self):
        metadata = pd.DataFrame({'video': [f'v{i}' for i in range(30)],
            'intended_emotion': ['a', 'b'] * 15, 'rating_arousal': np.arange(30, dtype=float)})
        prior = {'levels': ['a', 'b'], 'covariance': np.array([[2., .5], [.5, 1.]]),
            'noise': np.array([.5, 1., 2.]), 'profile': np.array([1., 2.])}
        allowed, query = np.arange(18), np.arange(18, 30)
        for criterion in ['mse', 'mae']:
            before = policy.select(metadata, prior, allowed, query, criterion)
            self.assertEqual(len(set(before)), 10)
            self.assertTrue(set(before).issubset(allowed))
            changed = metadata.copy()
            changed.rating_arousal = np.nan
            changed['rating_valence'] = 9.
            np.testing.assert_array_equal(before, policy.select(changed, prior, allowed, query, criterion))
        with self.assertRaises(ValueError):
            policy.select(metadata, prior, allowed, [1, 20], 'mae')

    def test_noise_weights_and_duplicate_video_budget(self):
        prior = {'levels': ['a'], 'covariance': np.array([[2.]]), 'profile': np.array([1.]), 'noise': np.ones(4)}
        temperatures, weights = policy.noise_prior(prior)
        self.assertEqual(len(temperatures), 21)
        self.assertTrue(np.all(temperatures > 0))
        self.assertAlmostEqual(weights.sum(), 1.)
        metadata = pd.DataFrame({'video': ['repeated'] * 11 + [f'q{i}' for i in range(5)], 'intended_emotion': ['a'] * 16})
        with self.assertRaises(ValueError):
            policy.select(metadata, prior, np.arange(11), np.arange(11, 16), 'mse')


if __name__ == '__main__':
    unittest.main()
