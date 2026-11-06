import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from absolute_loss import ZeroTieAbsoluteError


class AbsoluteLossChecks(unittest.TestCase):
    def test_weighted_gradients_at_ties_and_output_buffers(self):
        y = np.array([0., 1., -1.])
        raw = np.zeros((3, 1))
        weights = np.array([2., 3., 4.])
        loss = ZeroTieAbsoluteError(sample_weight=weights)
        buffer = np.empty((3, 1), dtype=np.float32)
        g, h = loss.gradient_hessian(y, raw, sample_weight=weights, gradient_out=buffer)
        self.assertTrue(np.shares_memory(g, buffer))
        np.testing.assert_array_equal(g.ravel(), [0, -3, 4])
        np.testing.assert_array_equal(loss.gradient(y, raw, sample_weight=weights).ravel(), [0, -3, 4])
        values, combined = loss.loss_gradient(y, raw, sample_weight=weights)
        np.testing.assert_array_equal(combined.ravel(), [0, -3, 4])
        np.testing.assert_array_equal(values.ravel(), [0, 3, 4])
        np.testing.assert_array_equal(h.ravel(), weights)
        self.assertFalse(loss.constant_hessian)

    def test_separable_weighted_signal_learns_with_tied_or_unique_median(self):
        x = np.tile(np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), (100, 1))
        y = np.where(x[:, 1] == 1, 2., -2.)
        with threadpool_limits(limits=1):
            for weights in [np.ones(len(y)), np.where(y < 0, 2., 1.)]:
                model = HistGradientBoostingRegressor(loss=ZeroTieAbsoluteError(sample_weight=weights),
                    learning_rate=.05, max_iter=150, max_leaf_nodes=7, min_samples_leaf=40,
                    l2_regularization=10, categorical_features=[True, True], early_stopping=False,
                    random_state=20261109).fit(x, y, sample_weight=weights)
                self.assertLess(np.average(abs(model.predict(x) - y), weights=weights), .01)


if __name__ == '__main__':
    unittest.main()
