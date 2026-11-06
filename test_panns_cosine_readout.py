import unittest

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import panns_cosine_readout as m
from test_acoustic_mean_readout import data


def fixture():
    train, valid, old = data(); rng = np.random.default_rng(41)
    arrays = {'embedding': rng.normal(size=(128, 2048)), 'tags': rng.uniform(size=(128, 527)),
        'available': old['available']}
    for view in ['embedding', 'tags']:
        arrays[view][~arrays['available']] = np.nan
    return train, valid, arrays


class CenteredSoundChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_exact_full_trial_solution_and_unused_rows_cannot_fit(self):
        rng = np.random.default_rng(7); x = rng.normal(size=(15, 9))
        tx = np.array([0, 2, 2, 1, 0, 3, 4, 4, 4, 1]); vx = np.array([5, 6, 7])
        people = np.array(['a'] * 2 + ['b'] * 3 + ['c'] * 5); y = rng.normal(size=(10, 2))
        actual = m.bounded_ridge(x, tx, vx, y, people)
        center = x[tx].mean(axis=0)
        z = x - center
        norm = np.linalg.norm(z, axis=1)
        z /= np.maximum(norm, 1e-10)[:, None]; z[norm <= 1e-10] = 0.
        self.assertLessEqual(abs(z @ z.T).max(), 1 + 1e-12)
        _, index, count = np.unique(people, return_inverse=True, return_counts=True)
        weights = 1 / count[index]; weights /= weights.mean()
        for alpha in m.ALPHAS:
            fit = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky').fit(z[tx], y, sample_weight=weights)
            np.testing.assert_allclose(actual[alpha][1], fit.predict(z[vx]), rtol=0, atol=1e-12)
        x[8:] = np.nan
        again = m.bounded_ridge(x, tx, vx, y, people)
        for alpha in m.ALPHAS:
            np.testing.assert_array_equal(actual[alpha][1], again[alpha][1])

    def test_rare_coordinate_cannot_cause_unbounded_similarity_extrapolation(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(42, 4)); x[:40, 3] *= 1e-8
        tx = np.tile(np.arange(40), 4); vx = np.array([40, 41])
        people = np.repeat(np.arange(4), 40); y = (2 * x[tx, 0])[:, None]
        x[41, 3] = 1e4
        first = m.bounded_ridge(x, tx, vx, y, people)
        x[41, 3] = 1e8
        second = m.bounded_ridge(x, tx, vx, y, people)
        for alpha in m.ALPHAS:
            np.testing.assert_array_equal(first[alpha][1][0], second[alpha][1][0])
            self.assertLess(abs(second[alpha][1][1, 0]), .001)
            self.assertLess(abs(first[alpha][1][1, 0] - second[alpha][1][1, 0]), .001)

    def test_semantic_inheritance_query_blind_calibration_and_missing_fallback(self):
        train, valid, arrays = fixture()
        bank, diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        legacy_arrays = {'mean': arrays['embedding'], 'sequence': arrays['tags'], 'available': arrays['available']}
        _, previous = m.reference.fit_bank(train, valid.drop(columns='rating_arousal'), legacy_arrays)
        self.assertEqual(diagnostic['models']['semantic'], previous['models']['semantic'])
        for item in diagnostic['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            self.assertEqual(item['training_keys_sha256'], m.key_sha(m.previous.strict_training(train, held)))
        poison = valid.copy(); poison.rating_arousal = 'unread outcome'
        raw, _ = m.fit_means(train, poison, arrays)
        for name in m.MEANS:
            np.testing.assert_array_equal(raw[name], bank[name]['raw'])
        full = m.predictions(valid, np.arange(len(valid)), bank)
        hidden = valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
        blind = m.predictions(hidden, np.arange(len(valid)), bank)
        for head, values in full.items():
            np.testing.assert_array_equal(values, blind[head])
            np.testing.assert_array_equal(values[-2:], full['semantic__' + head.rsplit('__', 1)[1]][-2:])
        hidden.loc[:9, 'rating_arousal'] = 1.
        changed = m.predictions(hidden, np.arange(len(valid)), bank)
        self.assertGreater(np.max(abs(changed['audio_cos_context_embedding_a1__half'] - full['audio_cos_context_embedding_a1__half'])), .01)
        for view in ['embedding', 'tags']:
            arrays[view][arrays['available']] = 1.
        raw, _ = m.fit_means(train, poison, arrays)
        for name, spec in m.MEANS.items():
            if spec is not None and spec[0] == 'context':
                np.testing.assert_array_equal(raw[name], raw['semantic'])


if __name__ == '__main__':
    unittest.main()
