import unittest

import numpy as np
import pandas as pd

import crossed_calibration_policy as policy


class CrossedPolicyTest(unittest.TestCase):
    def data(self):
        frame = pd.DataFrame({'intended_emotion': ['a', 'b'] * 15,
            'pre_default': ['x', 'y', 'z'] * 10, 'video': [f'v{i}.mp4' for i in range(30)],
            'rating_arousal': np.arange(30)})
        reference = {'levels': ['a', 'b'], 'mean': np.zeros(2), 'covariance': np.array([[1., .2], [.2, 1.5]]),
            'profile': np.array([.5, 2.]), 'noise': np.array([.4, 1., 2.]), 'population_noise': 1.}
        prior = {'reference': reference, 'default_levels': ['x', 'y', 'z'], 'covariance': np.zeros((5, 5))}
        prior['covariance'][:2, :2] = reference['covariance']
        return frame, prior

    def test_zero_default_covariance_reduces_to_original_allocation(self):
        frame, prior = self.data()
        allowed, query = np.arange(18), np.arange(18, 30)
        for criterion in ['mse', 'mae']:
            expected = policy.original.select(frame, prior['reference'], allowed, query, criterion)
            chosen = policy.select(frame, prior, allowed, query, criterion)
            np.testing.assert_array_equal(chosen, expected)

    def test_query_default_covariance_changes_informative_selection(self):
        frame, prior = self.data()
        frame.intended_emotion = 'a'
        frame.pre_default = ['x'] * 9 + ['y'] * 21
        prior['default_levels'] = ['x', 'y']
        prior['covariance'] = np.diag([.01, .01, 1., 4.])
        selected = policy.select(frame, prior, np.arange(18), np.arange(18, 30), 'mae')
        self.assertEqual(selected[0], 9)
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(len(selected), 10)

    def test_outcome_blinding_and_video_budget(self):
        frame, prior = self.data()
        allowed, query = np.arange(18), np.arange(18, 30)
        before = policy.select(frame, prior, allowed, query, 'mse')
        frame.rating_arousal = np.nan
        frame['rating_valence'] = 'hidden'
        np.testing.assert_array_equal(before, policy.select(frame, prior, allowed, query, 'mse'))
        self.assertTrue(set(frame.video.iloc[before]).isdisjoint(frame.video.iloc[query]))
        frame.loc[0, 'video'] = frame.video.iloc[query[0]]
        with self.assertRaises(ValueError):
            policy.select(frame, prior, allowed, query, 'mse')

    def test_invalid_covariance_and_insufficient_distinct_videos_rejected(self):
        frame, prior = self.data()
        prior['covariance'][0, 0] = -1.
        with self.assertRaises(ValueError):
            policy.select(frame, prior, np.arange(18), np.arange(18, 30), 'mae')
        frame, prior = self.data()
        frame.loc[:17, 'video'] = 'same.mp4'
        with self.assertRaises(ValueError):
            policy.select(frame, prior, np.arange(18), np.arange(18, 30), 'mae')


if __name__ == '__main__':
    unittest.main()
