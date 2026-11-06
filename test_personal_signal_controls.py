"""The added controls separate a rating-offset gain from physiological information."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import personal_signal_kernel as kernel
import cohort4_personal_signal_study as v1
import cohort4_personal_signal_study_v2 as v2
from test_cbramod_readout import fixture


class SignalControlChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_constant_can_improve_offset_without_signal_information(self):
        frame = pd.DataFrame({'rating_arousal': [7.] * 10 + [np.nan] * 6})
        zero, constant = np.zeros((16, 16)), np.ones((16, 16))
        quality, prediction = kernel.predict(frame, np.full(16, 5.), zero, zero, constant,
            0., 4., np.ones(16), [1.], [1.], np.full(6, 5.), np.ones(16, dtype=bool))
        np.testing.assert_array_equal(quality, 5.)
        np.testing.assert_allclose(prediction, 5 + 80 / 41, rtol=0, atol=5e-10)

    def test_v2_preserves_all_v1_heads_and_adds_real_nonsignal_controls(self):
        frame, arrays = fixture()
        arrays['quality'] = np.random.default_rng(556).normal(size=(len(frame), 8))
        valid = frame.loc[frame.participant_id.eq('P0')].reset_index(drop=True)
        train = frame.loc[~frame.participant_id.eq('P0')]
        first, _ = v1.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        second, diagnostics = v2.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        self.assertEqual(set(second['signals']) - set(first['signals']), {'constant_offset', 'quality_rbf'})
        np.testing.assert_array_equal(second['signals']['constant_offset']['kernel'], 1.)
        self.assertGreaterEqual(np.linalg.eigvalsh(second['signals']['quality_rbf']['kernel']).min(), -1e-10)
        positions = np.arange(len(valid))
        a, b = v1.predictions(valid, positions, first), v2.predictions(valid, positions, second)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(b), 10)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        blind = v2.predictions(hidden, positions, second)
        for name in b:
            np.testing.assert_array_equal(b[name], blind[name])
        for name in ['constant_offset', 'quality_rbf']:
            choice = diagnostics['signals'][name]
            self.assertEqual(choice['strength'], kernel.STRENGTHS[int(np.argmax(choice['evidence']))])


if __name__ == '__main__':
    unittest.main()
