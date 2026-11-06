import unittest

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import stimulus_mean_readout as m
from test_cbramod_readout import fixture


def data():
    frame, arrays = fixture()
    frame['visual_row'] = frame.feature_row
    random = np.random.default_rng(20261111)
    arrays['quality'] = random.normal(size=(len(frame), 4))
    arrays['mean'] = random.normal(size=(len(frame), 12))
    arrays['sequence'] = random.normal(size=(len(frame), 60))
    valid = frame.loc[frame.participant_id.eq('P0')].reset_index(drop=True)
    train = m.previous.strict_training(frame, valid)
    return frame, train, valid, arrays


class StimulusMeanChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_duplicate_compression_equals_full_trial_primal_and_unused_rows_cannot_fit(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(15, 9))
        tr = np.array([0, 2, 2, 1, 0, 3, 4, 4, 4, 1])
        va = np.array([5, 6, 7])
        y, people = rng.normal(size=(10, 2)), np.array(['a'] * 2 + ['b'] * 3 + ['c'] * 5)
        actual = m.content_ridge(x, tr, va, y, people, [.1, 1., 10.])
        centered = x - x[tr].mean(axis=0)
        centered /= np.maximum(np.linalg.norm(centered, axis=1), 1e-10)[:, None]
        _, inv, count = np.unique(people, return_inverse=True, return_counts=True)
        weight = 1 / count[inv];weight /= weight.mean()
        for alpha in actual:
            estimator = Ridge(alpha=alpha, fit_intercept=False, solver='cholesky').fit(centered[tr], y, sample_weight=weight)
            np.testing.assert_allclose(actual[alpha][0], estimator.predict(centered[tr]), rtol=0, atol=1e-12)
            np.testing.assert_allclose(actual[alpha][1], estimator.predict(centered[va]), rtol=0, atol=1e-12)
        x[8:] = 1e9
        again = m.content_ridge(x, tr, va, y, people, list(actual))
        for alpha in actual:
            np.testing.assert_array_equal(actual[alpha][1], again[alpha][1])

    def test_query_blind_inherited_controls_exact_pixels_relevant_constant_pixels_zero(self):
        _, train, valid, arrays = data()
        actual, _ = m.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        poison = valid.copy();poison.rating_arousal = 'forbidden outcome'
        again, _ = m.fit_means(train, poison, arrays)
        for name in actual:
            np.testing.assert_array_equal(actual[name], again[name])
        old, _ = m.previous.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        for name in ['semantic', 'quality']:
            np.testing.assert_array_equal(actual[name], old[name])
        self.assertGreater(np.max(abs(actual['vision_context_mean_a0.1'] - actual['quality'])), .01)
        arrays['mean'][:] = 1.; arrays['sequence'][:] = 1.
        constant, _ = m.fit_means(train, poison, arrays)
        for name, spec in m.MEANS.items():
            if spec is not None and spec[0] == 'context':
                np.testing.assert_array_equal(constant[name], constant['quality'])

    def test_nested_key_exclusions_own_ten_labels_and_signal_controls(self):
        _, train, valid, arrays = data()
        bank, diagnostics = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        self.assertEqual(len(diagnostics['inner_folds']), train.participant_id.nunique())
        for item in diagnostics['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            self.assertEqual(item['training_keys_sha256'], m.key_sha(m.previous.strict_training(train, held)))
        a = m.predictions(valid, np.arange(len(valid)), bank)
        hidden = valid.copy();hidden.loc[10:, 'rating_arousal'] = np.nan
        b = m.predictions(hidden, np.arange(len(valid)), bank)
        self.assertEqual(len(a), 56)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        hidden.loc[:9, 'rating_arousal'] = 1.
        c = m.predictions(hidden, np.arange(len(valid)), bank)
        self.assertGreater(np.max(abs(a['vision_context_mean_a1__half'] - c['vision_context_mean_a1__half'])), .01)


if __name__ == '__main__':
    unittest.main()
