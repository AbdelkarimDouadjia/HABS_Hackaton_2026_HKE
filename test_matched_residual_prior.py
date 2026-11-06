import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from test_spectral_readouts import fixture
import matched_residual_prior as model


class MatchedPriorChecks(unittest.TestCase):
    def test_semantic_parity_and_inner_video_exclusion_without_person_centering(self):
        train, valid, _ = fixture()
        shared = train.copy()
        shared.loc[shared.index[shared.participant_id.eq('0')][0], 'video'] = 'shared.mp4'
        shared.loc[shared.index[shared.participant_id.eq('1')][0], 'video'] = 'folder/SHARED.mp4'
        with threadpool_limits(limits=1):
            deltas, _ = model.context.adjustments(train, valid)
            for base in model.BASES:
                actual = model.semantic_prediction(train, valid, base)
                expected = model.context.context.median_prior(train, valid, 'intended_emotion') + deltas[f'pre_{base}_response']
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            residual, records = model.crossfit_residuals(shared, 'theme')
            held = shared.loc[shared.participant_id.eq('0')]
            inner = shared.loc[shared.participant_id.ne('0') & ~np.isin(model.video_keys(shared.video), model.video_keys(held.video))]
            expected = held.rating_arousal.to_numpy() - model.semantic_prediction(inner, held, 'theme')
        counts = {record['participant_id']: record['inner_train_rows'] for record in records}
        self.assertEqual(counts['0'], 71)
        self.assertEqual(counts['1'], 71)
        np.testing.assert_array_equal(residual[shared.participant_id.eq('0')], expected)

    def test_homogeneous_posterior_matches_original_and_hetero_matches_analytic(self):
        train, valid, _ = fixture()
        with threadpool_limits(limits=1):
            old = model.hierarchy.fit_prior(train, 'latent_0.5')
            new = {**old, 'profile': np.ones(len(old['levels']))}
            residual = np.linspace(-2, 2, 10)
            for adaptive in [False, True]:
                np.testing.assert_allclose(model.conditional_adjustment(new, valid, residual, adaptive),
                    model.hierarchy.conditional_adjustment(old, valid, residual, adaptive), rtol=0, atol=1e-12)
        frame = pd.DataFrame({'intended_emotion': ['a'] * 5 + ['b'] * 5 + ['a', 'b']})
        prior = {'levels': ['a', 'b'], 'covariance': np.eye(2), 'profile': np.array([.25, 4.]),
            'noise': np.ones(4), 'population_noise': 1.}
        posterior = model.conditional_adjustment(prior, frame, np.r_[np.zeros(5), np.full(5, 3.)], False)
        np.testing.assert_allclose(posterior, [0., 15 / 9], rtol=0, atol=1e-9)
        prior['profile'] = np.ones(2)
        homogeneous = model.conditional_adjustment(prior, frame, np.r_[np.zeros(5), np.full(5, 3.)], False)
        self.assertLess(posterior[1], homogeneous[1])

    def test_profile_recovers_high_variation_category_and_positive_covariance(self):
        rng = np.random.default_rng(529)
        rows, values = [], []
        for person in range(24):
            offset = rng.normal(0, .6)
            for category, sigma, bias in [('a', .2, .25), ('b', 2., -.4), ('c', .4, 0.)]:
                for _ in range(8):
                    rows.append({'participant_id': str(person), 'intended_emotion': category})
                    values.append(offset + bias + rng.normal(0, sigma))
        frame = pd.DataFrame(rows)
        with threadpool_limits(limits=1):
            heterogeneous = model.fit_prior(frame, values, .5, True)
            homogeneous = model.fit_prior(frame, values, .5, False)
        self.assertGreater(heterogeneous['profile'][1], heterogeneous['profile'][0] * 3)
        self.assertGreater(heterogeneous['profile'][1], heterogeneous['profile'][2] * 2)
        self.assertGreater(np.linalg.eigvalsh(heterogeneous['covariance']).min(), 0)
        self.assertTrue((heterogeneous['noise'] >= .1).all())
        np.testing.assert_array_equal(homogeneous['profile'], np.ones(3))
        with self.assertRaises(ValueError):
            model.fit_prior(frame, np.zeros((len(frame), 1)), .5, True)

    def test_query_and_post_task_reports_cannot_affect_any_head(self):
        train, valid, _ = fixture()
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'hidden post-task information'
        with threadpool_limits(limits=1):
            bank, diagnostics = model.fit_bank(train)
            a = model.predict(train, valid, bank)
            b = model.predict(train, hidden, bank)
        self.assertEqual(len(a), 16)
        self.assertEqual(set(diagnostics), {'theme', 'combined'})
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
            self.assertTrue(np.isfinite(a[name]).all())
            self.assertTrue(((a[name] >= 1) & (a[name] <= 9)).all())


if __name__ == '__main__':
    unittest.main()
