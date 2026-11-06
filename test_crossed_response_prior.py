import unittest

import numpy as np
import pandas as pd

import crossed_response_prior as model


class CrossedResponsePriorTest(unittest.TestCase):
    def reference(self, people=3):
        return {'levels': ['a', 'b'], 'mean': np.zeros(2), 'covariance': np.array([[1., .2], [.2, 1.5]]),
            'profile': np.array([.5, 2.]), 'noise': np.linspace(.4, 2., people), 'population_noise': 1.}

    def frame(self):
        return pd.DataFrame({'intended_emotion': ['a', 'b'] * 9, 'pre_default': ['x', 'y', 'z'] * 6,
            'rating_arousal': np.linspace(2, 8, 18)})

    def test_zero_default_block_is_original_posterior_and_queries_are_hidden(self):
        frame, reference = self.frame(), self.reference()
        prior = {'reference': reference, 'default_levels': ['x', 'y', 'z'], 'covariance': np.zeros((5, 5))}
        prior['covariance'][:2, :2] = reference['covariance']
        residual = np.linspace(-2, 2, 10)
        np.testing.assert_allclose(model.conditional_adjustment(prior, frame, residual),
            model.old.conditional_adjustment(reference, frame, residual), rtol=0, atol=1e-10)
        raw = np.full(18, 5.)
        prediction = model.predict(frame, raw, prior)
        frame.loc[10:, 'rating_arousal'] = np.nan
        frame['rating_valence'] = 'hidden'
        np.testing.assert_array_equal(prediction, model.predict(frame, raw, prior))

    def test_joint_default_effect_transfers_between_intended_categories(self):
        frame = pd.DataFrame({'intended_emotion': ['a'] * 10 + ['b', 'b'],
            'pre_default': ['x', 'y'] * 6})
        reference = {'levels': ['a', 'b'], 'mean': np.zeros(2), 'covariance': .01 * np.eye(2),
            'profile': np.ones(2), 'noise': np.full(3, .2), 'population_noise': .2}
        prior = {'reference': reference, 'default_levels': ['x', 'y'], 'covariance': np.diag([.01, .01, 4., 4.])}
        residual = np.tile([3., -3.], 5)
        prediction = model.conditional_adjustment(prior, frame, residual)
        self.assertGreater(prediction[0], 2.)
        self.assertLess(prediction[1], -2.)
        np.testing.assert_allclose(model.old.conditional_adjustment(reference, frame, residual), 0., atol=1e-9)

    def test_missing_or_unknown_default_has_exact_reference_fallback(self):
        frame, reference = self.frame(), self.reference()
        prior = {'reference': reference, 'default_levels': ['x', 'y'], 'covariance': np.eye(4)}
        frame.loc[10:13, 'pre_default'] = [pd.NA, None, '', 'unseen']
        raw = np.full(len(frame), 5.)
        expected = np.clip(raw[10:] + model.old.conditional_adjustment(reference, frame,
            frame.rating_arousal.iloc[:10].to_numpy() - raw[:10]), 1, 9)
        predicted = model.predict(frame, raw, prior)
        np.testing.assert_array_equal(predicted[:4], expected[:4])
        with self.assertRaises(ValueError):
            model.conditional_adjustment(prior, frame, np.zeros(9))

    def test_fit_is_positive_definite_deterministic_and_all_missing_reduces_exactly(self):
        rng = np.random.default_rng(20261110)
        frame = pd.DataFrame({'participant_id': np.repeat(['P1', 'P2', 'P3'], 18),
            'intended_emotion': ['a', 'b'] * 27, 'pre_default': ['x', 'y', 'z'] * 18})
        residual, reference = rng.normal(size=len(frame)), self.reference()
        fitted, record = model.fit_prior(frame, residual, reference, .5)
        repeated, other = model.fit_prior(frame, residual, reference, .5)
        self.assertGreater(np.linalg.eigvalsh(fitted['covariance']).min(), 0)
        np.testing.assert_array_equal(fitted['covariance'], repeated['covariance'])
        self.assertEqual(record, other)
        frame.pre_default = pd.NA
        fitted, record = model.fit_prior(frame, residual, reference, .1)
        np.testing.assert_array_equal(fitted['covariance'], reference['covariance'])
        self.assertTrue(record['all_missing_exact_reference'])


if __name__ == '__main__':
    unittest.main()
