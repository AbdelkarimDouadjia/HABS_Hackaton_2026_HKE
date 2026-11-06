import unittest

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

import adaptive_calibration_policy as policy


class AdaptiveCalibrationTest(unittest.TestCase):
    def state(self):
        return {'temperatures': np.array([.3, 2.]), 'log_weights': np.log([.4, .6]),
            'means': np.array([[.2, -.1], [-.3, .4]]),
            'covariances': np.array([[[1., .2], [.2, 1.3]], [[.8, .1], [.1, 1.2]]])}

    def test_one_gaussian_risk_reduces_to_closed_form(self):
        state = self.state()
        for key in state:
            state[key] = state[key][:1]
        state['log_weights'] = np.zeros(1)
        row, queries, profile = np.array([1., .5]), np.eye(2), 1.2
        cross = state['covariances'][0] @ row
        expected = np.mean((queries @ cross) ** 2) / (row @ cross + state['temperatures'][0] * profile)
        self.assertAlmostEqual(policy.expected_mse_gain(state, row, queries, profile, nodes=8), expected, places=12)

    def test_mixture_quadrature_matches_independent_scalar_integration(self):
        state = self.state()
        row, queries, profile = np.array([1., .3]), np.eye(2), .7
        w = np.exp(state['log_weights'])
        means = state['means'] @ row
        variance = np.array([row @ c @ row + t * profile for c, t in zip(state['covariances'], state['temperatures'])])
        current = w @ (state['means'] @ queries.T)

        def integrand(y):
            density = w * norm.pdf(y, loc=means, scale=np.sqrt(variance))
            if density.sum() < 1e-280:
                return 0.
            conditional = np.stack([queries @ (m + c @ row * (y - mu) / v)
                for m, c, mu, v in zip(state['means'], state['covariances'], means, variance)])
            predicted = density @ conditional / density.sum()
            return float(density.sum() * np.mean((predicted - current) ** 2))

        expected, error = quad(integrand, -np.inf, np.inf, epsabs=1e-10)
        self.assertLess(error, 1e-8)
        self.assertAlmostEqual(policy.expected_mse_gain(state, row, queries, profile, nodes=64), expected, places=7)

    def test_sequential_update_matches_batch_latent_posterior_and_noise_evidence(self):
        covariance = np.array([[1., .3], [.3, 1.5]])
        temperatures, weights = np.array([.2, 1., 3.]), np.array([.2, .5, .3])
        state = {'temperatures': temperatures, 'log_weights': np.log(weights), 'means': np.zeros((3, 2)),
            'covariances': np.repeat(covariance[None], 3, axis=0)}
        design = np.tile(np.eye(2), (5, 1))
        residual, profile = np.linspace(-2, 3, 10), np.linspace(.5, 1.5, 10)
        for row, y, p in zip(design, residual, profile):
            state = policy.update(state, row, y, p)
        logs = []
        for k, (temperature, weight) in enumerate(zip(temperatures, weights)):
            a = design @ covariance @ design.T + temperature * np.diag(profile)
            cross = covariance @ design.T
            np.testing.assert_allclose(state['means'][k], cross @ np.linalg.solve(a, residual), atol=1e-12, rtol=0)
            np.testing.assert_allclose(state['covariances'][k], covariance - cross @ np.linalg.solve(a, cross.T), atol=1e-12, rtol=0)
            logs.append(np.log(weight) - .5 * (np.linalg.slogdet(a)[1] + residual @ np.linalg.solve(a, residual)))
        np.testing.assert_allclose(state['log_weights'], np.asarray(logs) - logsumexp(logs), atol=1e-12, rtol=0)

    def test_responses_update_future_risk(self):
        state = self.state()
        low = policy.update(state, np.array([1., 0.]), 0., 1.)
        high = policy.update(state, np.array([1., 0.]), 6., 1.)
        self.assertGreater(np.exp(high['log_weights']) @ high['temperatures'], np.exp(low['log_weights']) @ low['temperatures'])
        gain_low = policy.expected_mse_gain(low, np.array([0., 1.]), np.eye(2), 1.)
        gain_high = policy.expected_mse_gain(high, np.array([0., 1.]), np.eye(2), 1.)
        self.assertGreater(abs(gain_low - gain_high), .01)

    def test_oracle_reads_only_own_ten_and_unread_outcomes_cannot_change_selection(self):
        frame = pd.DataFrame({'intended_emotion': ['a', 'b'] * 15, 'pre_default': ['x', 'y', 'z'] * 10,
            'video': [f'v{i}.mp4' for i in range(30)], 'rating_arousal': ['forbidden'] * 30})
        reference = {'levels': ['a', 'b'], 'mean': np.zeros(2), 'covariance': np.eye(2),
            'profile': np.ones(2), 'noise': np.array([.4, 1., 2.]), 'population_noise': 1.}
        prior = {'reference': reference, 'default_levels': ['x', 'y', 'z'], 'covariance': np.eye(5)}
        answers, calls = np.linspace(2, 8, 30), []

        def reveal(index):
            self.assertIn(index, range(18))
            self.assertNotIn(index, calls)
            calls.append(index)
            return answers[index]

        selected, trace = policy.select(frame, prior, np.full(30, 5.), np.arange(18), np.arange(18, 30), reveal, nodes=8)
        self.assertEqual(calls, selected.tolist())
        self.assertEqual(len(calls), 10)
        self.assertEqual([item['selected_position'] for item in trace], calls)
        altered = np.full(30, 999.)
        altered[selected] = answers[selected]
        other, _ = policy.select(frame, prior, np.full(30, 5.), np.arange(18), np.arange(18, 30), lambda index: altered[index], nodes=8)
        np.testing.assert_array_equal(selected, other)
        with self.assertRaises(ValueError):
            policy.select(frame, prior, np.full(30, 5.), np.arange(18), np.arange(18, 30), lambda index: np.nan, nodes=8)


if __name__ == '__main__':
    unittest.main()
