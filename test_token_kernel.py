import unittest

import numpy as np
from sklearn.linear_model import Ridge

import token_kernel as m


class TokenKernelChecks(unittest.TestCase):
    def test_flatten_preserves_all_channel_time_coordinates(self):
        tensor = np.arange(62 * 10 * 200, dtype=np.float32).reshape(1, 62, 10, 200)
        vector = m.flatten(tensor)
        self.assertEqual(vector.shape, (1, 124000))
        np.testing.assert_array_equal(vector.reshape(tensor.shape), tensor)
        tensor[0, 7, 8, 9] = np.nan
        with self.assertRaises(ValueError):
            m.flatten(tensor)

    def test_fold_local_kernel_matches_explicit_feature_alignment(self):
        rng = np.random.default_rng(996)
        x = rng.normal(size=(65, 30))
        people = np.repeat(np.arange(5), 13)
        train = np.r_[np.arange(0, 10), np.arange(13, 23), np.arange(26, 36)]
        valid = np.r_[np.arange(39, 49), np.arange(52, 62)]
        raw = m.gram(x, block=7)
        np.testing.assert_allclose(raw, x @ x.T / 30, rtol=0, atol=1e-14)
        for within in [False, True]:
            a, b = x[train].copy(), x[valid].copy()
            if within:
                for values, ids in [(a, people[train]), (b, people[valid])]:
                    for pid in np.unique(ids):
                        values[ids == pid] -= values[ids == pid].mean(axis=0)
            center = a.mean(axis=0)
            a, b = a - center, b - center
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            aa, bb = m.prepare(raw, train, valid, people, within)
            np.testing.assert_allclose(aa, a @ a.T, rtol=0, atol=1e-12)
            np.testing.assert_allclose(bb, b @ a.T, rtol=0, atol=1e-12)
        changed = x.copy()
        unused = np.flatnonzero(~np.isin(np.arange(len(x)), np.r_[train, valid]))
        changed[unused] = 1e8
        altered = m.gram(changed)
        for within in [False, True]:
            a, b = m.prepare(raw, train, valid, people, within)
            aa, bb = m.prepare(altered, train, valid, people, within)
            np.testing.assert_allclose(a, aa, rtol=0, atol=1e-12)
            np.testing.assert_allclose(b, bb, rtol=0, atol=1e-12)
        constant, cross = m.prepare(np.ones((65, 65)), train, valid, people)
        np.testing.assert_array_equal(constant, 0.)
        np.testing.assert_array_equal(cross, 0.)

    def test_weighted_kernel_ridge_matches_primal_ridge(self):
        rng = np.random.default_rng(997)
        x, z = rng.normal(size=(45, 15)), rng.normal(size=(9, 15))
        y = rng.normal(size=45)
        people = np.r_[np.zeros(10), np.ones(15), np.full(20, 2)]
        weights = np.r_[np.full(10, 1 / 10), np.full(15, 1 / 15), np.full(20, 1 / 20)]
        weights /= weights.mean()
        direct = Ridge(alpha=.1, fit_intercept=False, solver='cholesky').fit(x, y, sample_weight=weights)
        a, b = m.ridge(x @ x.T, z @ x.T, y, people, .1)
        np.testing.assert_allclose(a, direct.predict(x), rtol=0, atol=1e-11)
        np.testing.assert_allclose(b, direct.predict(z), rtol=0, atol=1e-11)


if __name__ == '__main__':
    unittest.main()
