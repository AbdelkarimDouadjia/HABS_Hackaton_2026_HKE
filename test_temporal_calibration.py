import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import temporal_calibration as model


class TemporalCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'start_s': np.arange(16) * 22., 'intended_emotion': ['a', 'b'] * 8,
            'rating_arousal': [5.] * 10 + [np.nan] * 6})
        self.prior = {'levels': ['a', 'b'], 'covariance': np.array([[1.3, .4], [.4, 1.1]]),
            'profile': np.array([.8, 1.25]), 'noise': np.array([1., 2., 3.]),
            'population_noise': 2., 'mean': np.array([.1, -.1])}

    def test_kernel_time_and_reordering(self):
        matrix = model.kernel(self.frame, 2.)
        self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0)
        np.testing.assert_allclose(np.diag(matrix), 1)
        self.assertGreater(matrix[0, 1], matrix[0, 6])
        order = np.random.default_rng(7).permutation(len(self.frame))
        np.testing.assert_array_equal(model.kernel(self.frame.iloc[order], 2.), matrix[np.ix_(order, order)])
        shifted = self.frame.copy()
        shifted.start_s = shifted.start_s * 3 + 1000
        np.testing.assert_allclose(matrix, model.kernel(shifted, 2.))

    def test_static_posterior_parity_and_hidden_query_values(self):
        residual = np.linspace(-1, 2, 10)
        covariance, _ = model.components(self.prior, self.frame)
        np.testing.assert_array_equal(model.condition(self.prior, self.frame, residual, covariance),
            model.static.conditional_adjustment(self.prior, self.frame, residual))
        with patch.object(model.static, 'semantic_prediction', return_value=np.full(16, 5.)):
            before = model.predict(None, self.frame, (self.prior, {2.: .8, 8.: .2}))
            changed = self.frame.copy()
            changed.loc[10:, 'rating_arousal'] = [1, 9, 1, 9, 1, 9]
            changed['rating_valence'] = np.arange(16)
            after = model.predict(None, changed, (self.prior, {2.: .8, 8.: .2}))
            for head in before:
                np.testing.assert_array_equal(before[head], after[head])


if __name__ == '__main__':
    unittest.main()
