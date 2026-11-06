import unittest

import numpy as np
import pandas as pd

import personal_theme_covariance as theme


class ThemeCovarianceTest(unittest.TestCase):
    def prior(self, people=3):
        return {'levels': ['a', 'b'], 'mean': np.zeros(2), 'covariance': np.array([[1., .2], [.2, 1.5]]),
            'profile': np.array([.5, 2.]), 'noise': np.linspace(.4, 2., people), 'population_noise': 1.}

    def test_zero_share_matches_original_and_hidden_fields_do_not_change_predictions(self):
        frame = pd.DataFrame({'intended_emotion': ['a', 'b'] * 10,
            'pre_theme': [f't{i % 7}' for i in range(20)], 'rating_arousal': np.arange(20)})
        prior, residual = self.prior(), np.linspace(-2., 2., 10)
        original = theme.model.conditional_adjustment(prior, frame, residual)
        np.testing.assert_allclose(theme.conditional_adjustment(prior, frame, residual, 0.), original, rtol=0, atol=1e-10)
        predicted = theme.conditional_adjustment(prior, frame, residual, .5)
        frame['rating_arousal'] = np.nan
        frame['rating_valence'] = 'hidden'
        np.testing.assert_array_equal(predicted, theme.conditional_adjustment(prior, frame, residual, .5))

    def test_missing_themes_are_independent_and_noise_is_positive_definite(self):
        frame = pd.DataFrame({'pre_theme': ['x', ' X ', pd.NA, None, '', 'y'], 'intended_emotion': ['a'] * 6})
        kernel = theme.theme_kernel(frame)
        self.assertEqual(kernel[0, 1], 1)
        np.testing.assert_array_equal(kernel[2:5, 2:5], np.eye(3))
        for share in theme.SHARES:
            _, covariance = theme.matrices(self.prior(), frame, share)
            self.assertGreater(np.linalg.eigvalsh(covariance).min(), 0.)
            np.testing.assert_allclose(np.diag(covariance), .5)

    def test_train_only_share_recovers_repeated_theme_correlation(self):
        rng = np.random.default_rng(20261110)
        people, themes, repeats = 20, 12, 2
        rows, residual = [], []
        for person in range(people):
            effect = rng.normal(0, np.sqrt(3), themes)
            for stimulus in range(themes):
                for _ in range(repeats):
                    rows.append({'participant_id': f'P{person:03}', 'intended_emotion': 'a', 'pre_theme': f't{stimulus}'})
                    residual.append(effect[stimulus] + rng.normal())
        prior = {'levels': ['a'], 'mean': np.zeros(1), 'covariance': np.array([[.01]]),
            'profile': np.ones(1), 'noise': np.full(people, 4.), 'population_noise': 4.}
        selected, record = theme.fit_share(pd.DataFrame(rows), np.asarray(residual), prior)
        self.assertEqual(selected, .75)
        self.assertLess(record['training_macro_nll_without_constant']['0.75'], record['training_macro_nll_without_constant']['0.0'])


if __name__ == '__main__':
    unittest.main()
