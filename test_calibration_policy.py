import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import calibration_policy as policy


def fixture():
    metadata = pd.DataFrame({'intended_emotion': np.repeat(['a', 'b', 'c', 'd'], 10),
        'video': [f'movie-{i}.mp4' for i in range(40)], 'rating_arousal': np.arange(40) % 9 + 1,
        'start_marker': np.arange(40) + 10000})
    prior = {'levels': ['a', 'b', 'c', 'd'], 'covariance': np.diag([2., 1., 3., 2.]), 'population_noise': .5}
    return metadata, prior


class CalibrationPolicyChecks(unittest.TestCase):
    def test_posterior_update_matches_precision_and_variance_reduction(self):
        rng = np.random.default_rng(23)
        a = rng.normal(size=(4, 4)); covariance = a @ a.T + np.eye(4)
        for _ in range(10):
            row = rng.normal(size=4)
            updated = policy.posterior_update(covariance, row, .7)
            exact = np.linalg.inv(np.linalg.inv(covariance) + np.outer(row, row) / .7)
            np.testing.assert_allclose(updated, exact, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(updated).min(), 0)
            self.assertGreaterEqual(np.linalg.eigvalsh(covariance - updated).min(), -1e-12)
            covariance = updated
        with self.assertRaises(ValueError):
            policy.posterior_update(covariance, row, 0.)

    def test_metadata_only_selection_coverage_and_common_video_queries(self):
        frame, prior = fixture()
        chosen = policy.select(frame, prior)
        hidden = frame.copy()
        for name in ['rating_arousal', 'rating_valence', 'final_emotion_label', 'participant_id']:
            hidden[name] = 'poisoned outcome or identity'
        alternative = policy.select(hidden, prior)
        for name, indices in chosen.items():
            np.testing.assert_array_equal(indices, alternative[name])
            self.assertEqual(len(indices), 10)
        np.testing.assert_array_equal(chosen['chronological'], np.arange(10))
        self.assertEqual(frame.iloc[chosen['coverage']].intended_emotion.nunique(), 4)
        self.assertEqual(frame.iloc[chosen['a_optimal']].intended_emotion.nunique(), 4)
        repeated = frame.copy()
        repeated.loc[39, 'video'] = 'folder/MOVIE-0.mp4'
        query = policy.common_query(repeated, chosen)
        self.assertNotIn(39, query)
        known = np.concatenate(list(chosen.values()))
        self.assertTrue(set(policy.video_keys(repeated.video.iloc[query])).isdisjoint(policy.video_keys(repeated.video.iloc[known])))
        for indices in chosen.values():
            ordered, positions = policy.ordered(frame, indices)
            np.testing.assert_array_equal(ordered.start_marker, frame.start_marker.iloc[positions])
            np.testing.assert_array_equal(positions[:10], indices)

    def test_reordered_prediction_ignores_unallocated_outcomes(self):
        from test_spectral_readouts import fixture as prediction_fixture
        import cohort4_prestimulus_study as context
        train, valid, _ = prediction_fixture()
        with threadpool_limits(limits=1):
            prior = context.context.distribution.previous.hierarchy.fit_prior(train, 'latent_0.5')
            selections = policy.select(valid, prior)
            query = policy.common_query(valid, selections)
            for indices in selections.values():
                ordered, positions = policy.ordered(valid, indices)
                hidden = ordered.copy()
                hidden.loc[10:, 'rating_arousal'] = np.nan
                a = context.predict(train, ordered)['ten_ratings']
                b = context.predict(train, hidden)['ten_ratings']
                for name in a:
                    np.testing.assert_array_equal(a[name], b[name])
                query_mask = context.context.distribution.previous.hierarchy.style.query_mask(ordered, 10)
                predicted_positions = positions[10:][query_mask]
                self.assertTrue(set(query).issubset(predicted_positions))


if __name__ == '__main__':
    unittest.main()
