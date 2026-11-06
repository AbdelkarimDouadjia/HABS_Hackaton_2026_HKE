import unittest
import numpy as np
from threadpoolctl import threadpool_limits
import affect_mean_readout as m
from test_acoustic_mean_readout import data


class AffectReadoutChecks(unittest.TestCase):
    def test_exact_original_regression_priors_own10_and_missing_fallback(self):
        with threadpool_limits(limits=1):
            train, valid, original = data()
            rng = np.random.default_rng(73)
            arrays = {'mean': rng.normal(size=(128, 18)), 'sequence': rng.normal(size=(128, 45)),
                'available': original['available']}
            for view in ['mean', 'sequence']:
                arrays[view][~arrays['available']] = np.nan
            bank, diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
            source, expected = m.reference.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
            self.assertEqual(diagnostic['inner_folds'], expected['inner_folds'])
            hidden = valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
            predicted = m.predictions(hidden, np.arange(len(valid)), bank)
            full = m.predictions(valid, np.arange(len(valid)), bank)
            inherited = m.reference.predictions(hidden, np.arange(len(valid)), source)
            for old_name, name in m.NAMES.items():
                self.assertEqual(diagnostic['models'][name], expected['models'][old_name])
                for style in m.STYLES:
                    np.testing.assert_array_equal(predicted[name+'__'+style], inherited[old_name+'__'+style])
                    np.testing.assert_array_equal(predicted[name+'__'+style], full[name+'__'+style])
                    np.testing.assert_array_equal(predicted[name+'__'+style][-2:], predicted['semantic__'+style][-2:])
            raw, _ = m.fit_means(train, hidden, arrays)
            alternate, _ = m.fit_means(train, hidden, {**arrays, 'sequence': arrays['sequence'] ** 2})
            for name, spec in m.MEANS.items():
                if spec is not None and spec[1] == 'mean':
                    np.testing.assert_array_equal(raw[name], alternate[name])
            self.assertGreater(np.max(abs(raw['affect_context_sequence_a20'] - alternate['affect_context_sequence_a20'])), .001)
            hidden.loc[:9, 'rating_arousal'] = 1.
            changed = m.predictions(hidden, np.arange(len(valid)), bank)
            self.assertGreater(np.max(abs(changed['affect_context_mean_a20__half'] - predicted['affect_context_mean_a20__half'])), .01)


if __name__ == '__main__':
    unittest.main()
