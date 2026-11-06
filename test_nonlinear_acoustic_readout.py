import unittest
import numpy as np
from threadpoolctl import threadpool_limits

import nonlinear_acoustic_readout as m
from test_acoustic_mean_readout import data


class NonlinearSoundChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_nonlinear_signal_and_unused_features_cannot_fit(self):
        x = np.linspace(-2, 2, 100)
        features = {'mean': x[:, None], 'dynamics': x[:, None]}
        tx = np.tile(np.arange(80), 10); vx = np.arange(80, 95)
        # Interleave validation support to test interpolation, rather than extrapolation.
        x[:] = np.random.default_rng(12).permutation(x)
        people = np.repeat(np.arange(10), 80)
        y = 2 * x[tx] ** 2 - 2
        actual = m.nonlinear_residuals(features, tx, vx, y, people)
        truth = 2 * x[vx] ** 2 - 2
        reference = np.mean(abs(truth - np.mean(y)))
        for name in ['rbf_mean_a1', 'rbf_dynamics_a1', 'hgb_l1', 'hgb_l2']:
            self.assertLess(np.mean(abs(truth - actual[name])), reference * .4, name)
        x[95:] = np.nan
        repeated = m.nonlinear_residuals(features, tx, vx, y, people)
        for name in actual:
            np.testing.assert_array_equal(actual[name], repeated[name])

    def test_duplicate_kernel_matches_full_trial_and_weighted_controls(self):
        from scipy.spatial.distance import cdist, pdist
        rng = np.random.default_rng(21)
        features = {'mean': rng.normal(size=(20, 3)), 'dynamics': rng.normal(size=(20, 2))}
        tx = np.array([0, 2, 2, 1, 0, 3, 4, 4, 4, 1] * 8)
        vx = np.array([5, 6, 7]); people = np.array(['a'] * 16 + ['b'] * 24 + ['c'] * 40)
        y = rng.normal(size=len(tx)); weight = m.weights(people)
        actual = m.nonlinear_residuals(features, tx, vx, y, people)
        center_y = np.average(y, weights=weight)
        self.assertEqual(actual['constant_mean'][0], center_y)
        self.assertEqual(actual['constant_median'][0], m.weighted_median(y, weight))
        for view, values in features.items():
            center, scale = values[tx].mean(axis=0), values[tx].std(axis=0)
            x, z = (values[tx] - center) / scale, (values[vx] - center) / scale
            width = np.median(pdist((values[np.unique(tx)] - center) / scale, 'sqeuclidean'))
            gram = np.exp(-cdist(x, x, 'sqeuclidean') / (2 * width))
            cross = np.exp(-cdist(z, x, 'sqeuclidean') / (2 * width))
            root = np.sqrt(weight)
            for alpha in [1., 20.]:
                coef = root * np.linalg.solve(gram * np.outer(root, root) + alpha * np.eye(len(tx)), root * (y - center_y))
                np.testing.assert_allclose(actual[f'rbf_{view}_a{alpha:g}'], center_y + cross @ coef, rtol=0, atol=1e-12)

    def test_blind_nested_priors_own10_and_missing_postcalibration_fallback(self):
        train, valid, arrays = data()
        self.assertEqual(m.feature_views(arrays)['dynamics'].shape, (128, 48))
        bank, diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        poison = valid.copy(); poison.rating_arousal = 'unread outcome'
        alternate, _ = m.fit_means(train, poison, arrays)
        for name in m.MEANS:
            np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        for item in diagnostic['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            self.assertEqual(item['training_keys_sha256'], m.key_sha(m.previous.strict_training(train, held)))
        full = m.predictions(valid, np.arange(len(valid)), bank)
        hidden = valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
        blind = m.predictions(hidden, np.arange(len(valid)), bank)
        for name in full:
            np.testing.assert_array_equal(full[name], blind[name])
        for name in m.MEANS:
            for style in m.STYLES:
                np.testing.assert_array_equal(full[name + '__' + style][-2:], full['semantic__' + style][-2:])
        hidden.loc[:9, 'rating_arousal'] = 1.
        changed = m.predictions(hidden, np.arange(len(valid)), bank)
        self.assertGreater(np.max(abs(changed['rbf_mean_a1_b1__half'] - full['rbf_mean_a1_b1__half'])), .01)


if __name__ == '__main__':
    unittest.main()
