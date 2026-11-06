import unittest
import numpy as np
from threadpoolctl import threadpool_limits

import panns_mean_readout as m
from test_acoustic_mean_readout import data


class PannsReadoutBindingChecks(unittest.TestCase):
    def test_view_bindings_exact_original_procedure_and_missing_fallback(self):
        with threadpool_limits(limits=1):
            train, valid, old = data(); rng = np.random.default_rng(41)
            arrays = {'embedding': rng.normal(size=(128, 2048)), 'tags': rng.uniform(size=(128, 527)),
                'available': old['available']}
            for name in ['embedding', 'tags']:
                arrays[name][~arrays['available']] = np.nan
            bank, diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
            original, source_diagnostic = m.reference.fit_bank(train, valid.drop(columns='rating_arousal'), m.bound_arrays(arrays))
            self.assertEqual(set(bank), set(m.MEANS))
            self.assertEqual(diagnostic['inner_folds'], source_diagnostic['inner_folds'])
            for old_name, name in m.NAMES.items():
                self.assertEqual(diagnostic['models'][name], source_diagnostic['models'][old_name])
            hidden = valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
            actual = m.predictions(hidden, np.arange(len(valid)), bank)
            legacy = m.reference.predictions(hidden, np.arange(len(valid)), original)
            for head, value in legacy.items():
                mean, style = head.split('__')
                np.testing.assert_array_equal(actual[m.NAMES[mean] + '__' + style], value)
                np.testing.assert_array_equal(value[-2:], actual['semantic__' + style][-2:])
            raw, _ = m.fit_means(train, hidden, arrays)
            changed = {**arrays, 'tags': arrays['tags'] ** 2}
            again, _ = m.fit_means(train, hidden, changed)
            for name, spec in m.MEANS.items():
                if spec is not None and spec[1] == 'embedding':
                    np.testing.assert_array_equal(raw[name], again[name])
            self.assertGreater(np.max(abs(raw['panns_context_tags_a20'] - again['panns_context_tags_a20'])), .001)


if __name__ == '__main__':
    unittest.main()
