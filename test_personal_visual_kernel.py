import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import personal_visual_kernel as m
from test_stimulus_mean_readout import data


class PersonalVisualChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_fold_only_centering_unused_row_poison_and_constant_content_zero(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=(12, 7))
        a = m.coordinates(values, [0, 1, 1, 2, 3], [4, 5])
        values[6:] = 1e12
        b = m.coordinates(values, [0, 1, 1, 2, 3], [4, 5])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_allclose(np.linalg.norm(a[0], axis=1), 1., rtol=0, atol=1e-15)
        x, z, present, available = m.coordinates(np.ones((12, 7)), [0, 1, 2, 3], [4, 5])
        self.assertFalse(present.any() or available.any())
        for kind in ['linear', 'rbf']:
            np.testing.assert_array_equal(m.signal.kernel(z, available, kind), np.zeros((2, 2)))

    def test_signal_strength_learns_real_visual_response_and_zero_strength_exact(self):
        t = np.linspace(-2, 2, 16)
        values = np.c_[np.cos(t), np.sin(t)]
        kernel = values @ values.T
        cases = [{'base': .02 * np.ones((16, 16)), 'kernel': kernel,
            'residual': values @ np.array([2. * s, 1.5]), 'profile': np.ones(16),
            'noise': np.array([.1]), 'weights': np.array([1.])} for s in [1, -1, 1.2]]
        strength, _ = m.signal.fit_strength(cases)
        self.assertGreater(strength, 0)
        _, _, valid, _ = data()
        n = len(valid)
        reference = np.linspace(2., 8., n-10)
        _, zero = m.signal.predict(valid, np.full(n, 5.), np.eye(n), np.eye(n), np.eye(n),
            0., 0., np.ones(n), np.array([1.]), np.array([1.]), reference, np.ones(n, dtype=bool))
        np.testing.assert_array_equal(zero, reference)

    def test_independent_visual_geometry_oracle_on_nontrivial_arrays(self):
        from verify_personal_visual_results import visual_oracle
        _, train, valid, arrays = data()
        for view in ['mean', 'sequence']:
            actual, available, width = visual_oracle(train, valid, arrays, view)
            _, expected, _, present = m.coordinates(arrays[view], train.visual_row, valid.visual_row)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(available, present)
            self.assertGreater(width, 0)

    def test_nested_prior_matches_fullmean_own_ten_and_real_query_blinding(self):
        _, train, valid, arrays = data()
        bank, diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        original, matching = m.content.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        self.assertEqual(diagnostic['inner_folds'], matching['inner_folds'])
        for base in m.BASES:
            for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                self.assertEqual(diagnostic['bases'][base][key], matching['models'][base][key])
        raw = m.predictions(valid, np.arange(len(valid)), bank)
        hidden = valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
        blind = m.predictions(hidden, np.arange(len(valid)), bank)
        parent = m.content.predictions(hidden, np.arange(len(valid)), original)
        for name in raw:
            np.testing.assert_array_equal(raw[name], blind[name])
        for base in m.BASES:
            np.testing.assert_array_equal(raw[base + '__joint'], parent[base + '__joint'])
        unknown = hidden.copy();unknown['pre_default'] = 'unseen_default'
        fallback = m.predictions(unknown, np.arange(len(valid)), bank)
        for base in m.BASES:
            for suffix in ['quality_linear', 'constant_offset', 'quality_rbf', 'mean_linear', 'mean_rbf', 'sequence_linear', 'sequence_rbf']:
                np.testing.assert_array_equal(fallback[base + '__' + suffix], fallback[base + '__joint'])
        hidden.loc[0, 'rating_arousal'] = np.nan
        with self.assertRaises(ValueError):
            m.predictions(hidden, np.arange(len(valid)), bank)


if __name__ == '__main__':
    unittest.main()
