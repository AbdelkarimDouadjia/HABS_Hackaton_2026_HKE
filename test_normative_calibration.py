import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from test_spectral_readouts import fixture
import normative_calibration as model


class NormativeCalibrationChecks(unittest.TestCase):
    def test_time_spread_uses_clock_and_distinct_video_identity(self):
        _, valid, _ = fixture()
        valid['start_s'] = np.r_[np.arange(10) * .1, np.arange(8) * 10 + 10]
        indices = model.time_spread(valid)
        self.assertEqual(len(np.unique(indices)), 10)
        self.assertEqual(indices[0], 0)
        self.assertIn(len(valid) - 1, indices)
        self.assertGreater(valid.start_s.iloc[indices].median(), 20)
        valid.loc[len(valid) - 1, 'video'] = 'folder/' + valid.video.iloc[0].upper()
        indices = model.time_spread(valid)
        self.assertEqual(len(set(model.policy.video_keys(valid.video.iloc[indices]))), 10)
        with self.assertRaises(ValueError):
            model.time_spread(valid.iloc[::-1])

    def test_identical_categories_reduce_to_original_and_missing_default_fallback(self):
        train, valid, _ = fixture()
        train['pre_default'] = train.intended_emotion
        valid['pre_default'] = valid.intended_emotion
        missing = valid.copy()
        missing['pre_default'] = None
        with threadpool_limits(limits=1):
            same = model.predict(train, valid)
            absent = model.predict(train, missing)
        for group in [same, absent]:
            for name, prediction in group.items():
                if '__' in name:
                    head = name.split('__', 1)[1]
                    np.testing.assert_allclose(prediction, group[head], rtol=0, atol=1e-12)

    def test_query_reports_blinded_for_genuinely_different_grouping(self):
        train, valid, _ = fixture()
        train['pre_default'] = np.where(np.arange(len(train)) % 3 == 0, 'surprise', train.intended_emotion)
        valid['pre_default'] = np.where(np.arange(len(valid)) % 3 == 0, 'surprise', valid.intended_emotion)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'poisoned post-task report'
        with threadpool_limits(limits=1):
            a = model.predict(train, valid)
            b = model.predict(train, hidden)
        self.assertEqual(len(a), 49)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
            self.assertTrue(np.isfinite(a[name]).all())
            self.assertTrue(((a[name] >= 1) & (a[name] <= 9)).all())


if __name__ == '__main__':
    unittest.main()
