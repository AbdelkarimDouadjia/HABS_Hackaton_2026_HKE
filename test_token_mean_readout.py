import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import cbramod_readout as previous
import token_kernel
import token_mean_readout as m
from test_cbramod_readout import fixture


def data():
    frame, arrays = fixture()
    frame['gram_row'] = frame.feature_row
    arrays['quality'] = np.random.default_rng(332).normal(size=(len(frame), 4))
    arrays['gram'] = token_kernel.gram(arrays['global'])
    arrays['gram_people'] = frame.participant_id.to_numpy()
    arrays['available'] = np.ones(len(frame), dtype=bool)
    arrays['available'][14:16] = False
    valid = frame.loc[frame.participant_id.eq('P0')].reset_index(drop=True)
    train = previous.strict_training(frame, valid)
    return frame, train, valid, arrays


class TokenMeanChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_hidden_outcomes_absent_controls_exact_and_signal_used(self):
        _, train, valid, arrays = data()
        actual, _ = m.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        poison = valid.copy()
        poison.rating_arousal = 'forbidden query label'
        repeated, _ = m.fit_means(train, poison, arrays)
        for name in actual:
            np.testing.assert_array_equal(actual[name], repeated[name])
        control, _ = previous.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        for name in ['semantic', 'quality']:
            np.testing.assert_array_equal(actual[name], control[name])
        self.assertGreater(np.max(abs(actual['token_raw_a0.1'] - actual['quality'])), .05)

    def test_constant_tokens_cannot_improve_by_adding_a_person_offset(self):
        _, train, valid, arrays = data()
        arrays['gram'][:] = 1.
        raw, _ = m.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        for name, spec in m.MEANS.items():
            if spec is not None:
                np.testing.assert_array_equal(raw[name], raw['quality'])

    def test_full_nested_bank_own10_and_missing_query_postcalibration_fallback(self):
        frame, train, valid, arrays = data()
        bank, diagnostics = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        self.assertEqual(len(diagnostics['inner_folds']), train.participant_id.nunique())
        for item in diagnostics['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = previous.strict_training(train, held)
            self.assertEqual(item['training_keys_sha256'], previous.key_sha(inner))
        positions = np.arange(len(valid))
        a = m.predictions(valid, positions, bank)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        b = m.predictions(hidden, positions, bank)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        for name, spec in m.MEANS.items():
            if spec is not None:
                for style in m.STYLES:
                    np.testing.assert_array_equal(a[name + '__' + style][-2:], a['quality__' + style][-2:])
        changed = hidden.copy()
        changed.loc[:9, 'rating_arousal'] = 1.
        c = m.predictions(changed, positions, bank)
        self.assertGreater(np.max(abs(c['token_raw_a0.1__half'] - a['token_raw_a0.1__half'])), .01)


if __name__ == '__main__':
    unittest.main()
