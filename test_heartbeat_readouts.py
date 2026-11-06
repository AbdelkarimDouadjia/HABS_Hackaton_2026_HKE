import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from test_spectral_readouts import fixture
import heartbeat_readouts as study


class HeartbeatReadoutChecks(unittest.TestCase):
    def test_query_blinding_controls_and_exact_missing_fallback(self):
        train, valid, _ = fixture()
        rng = np.random.default_rng(716)
        for name in study.features.FEATURES:
            train[name] = rng.normal(size=len(train))
            valid[name] = rng.normal(size=len(valid))
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'poisoned post-task report'
        missing = valid.copy()
        missing[sum(study.features.EEG_COLUMNS.values(), []) + study.ECG + study.nuisance.scalar.data.FEATURES] = np.nan
        with threadpool_limits(limits=1):
            a, diagnostics = study.predict(train, valid)
            b, other = study.predict(train, hidden)
            c, _ = study.predict(train, missing)
        self.assertEqual(diagnostics, other)
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name], b[setting][name])
                self.assertTrue(np.isfinite(a[setting][name]).all())
                self.assertTrue(((a[setting][name] >= 1) & (a[setting][name] <= 9)).all())
        for setting in c:
            for name, prediction in c[setting].items():
                if name.startswith('heartbeat_') and not name.startswith('heartbeat_quality_'):
                    control = 'pre_combined_response_b1' if setting == 'zero' else (
                        'pre_combined_response_b1_half_offset' if name.endswith('_half_offset') else 'pre_combined_response_b1_hierarchical')
                    np.testing.assert_array_equal(prediction, c[setting][control])
        self.assertEqual(len(a['zero']), 42)
        self.assertEqual(len(a['ten_ratings']), 97)


if __name__ == '__main__':
    unittest.main()
