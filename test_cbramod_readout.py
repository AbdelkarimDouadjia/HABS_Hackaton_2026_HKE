"""Leakage, fold-local scaling, signal response and post-calibration fallback checks."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cbramod_readout as m


def fixture():
    rng = np.random.default_rng(71)
    rows = []
    for person in range(8):
        for trial in range(16):
            rows.append({'participant_id': f'P{person}', 'day': 1,
                'start_marker': trial, 'video': f'person{person}_v{trial}.mp4',
                'intended_emotion': ['a', 'b'][trial % 2], 'pre_default': ['a', 'b'][trial % 2],
                'pre_expected': ['b', 'a'][trial % 2], 'pre_source': 'personal', 'pre_theme': 'theme'})
    frame = pd.DataFrame(rows)
    frame['feature_row'] = np.arange(len(frame))
    signal = rng.normal(size=(len(frame), 4))
    frame['rating_arousal'] = np.clip(5 + 2 * signal[:, 0] + rng.normal(size=len(frame)) * .2, 1, 9)
    arrays = {name: signal.copy() for name in ['scalar', 'global', 'regional']}
    arrays['quality'] = np.zeros((len(frame), 2))
    return frame, arrays


class ReadoutChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_hidden_outcomes_absent_and_signal_changes_predictions(self):
        frame, arrays = fixture()
        valid = frame.loc[frame.participant_id.eq('P0')]
        train = m.strict_training(frame, valid)
        actual, _ = m.fit_means(train, valid.drop(columns='rating_arousal'), arrays)
        poison = valid.copy()
        poison.rating_arousal = 'forbidden'
        repeated, _ = m.fit_means(train, poison, arrays)
        for name in m.MEANS:
            np.testing.assert_array_equal(actual[name], repeated[name])
        self.assertGreater(np.max(abs(actual['global_raw'] - actual['quality'])), .05)

    def test_scaling_uses_only_current_training_rows(self):
        frame, arrays = fixture()
        person = frame.loc[frame.participant_id.eq('P0')]
        arrays['global'][person.feature_row.iloc[-1]] = 1e8
        reduced = person.iloc[:-1]
        actual = m.feature_values(reduced, arrays, 'global', True)
        raw = arrays['global'][reduced.feature_row]
        lo, hi = np.quantile(raw, [.25, .75], axis=0)
        expected = np.clip((raw - np.median(raw, axis=0)) / (hi - lo), -5, 5)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        all_rows = m.feature_values(person, arrays, 'global', True)[:-1]
        self.assertGreater(np.max(abs(actual - all_rows)), 1e-3)

    def test_every_inner_fit_excludes_held_ids_and_video_aliases(self):
        frame, arrays = fixture()
        frame.loc[frame.start_marker.eq(0), 'video'] = 'shared.MP4'
        frame.loc[frame.start_marker.eq(1), 'video'] = 'directory/shared.mp4'
        calls = []

        def predictor(train, held, _):
            self.assertNotIn('rating_arousal', held)
            self.assertTrue(set(train.participant_id).isdisjoint(held.participant_id))
            self.assertTrue(set(m.video_keys(train.video)).isdisjoint(m.video_keys(held.video)))
            calls.append(train.copy())
            return {name: np.full(len(held), train.rating_arousal.mean()) for name in m.MEANS}, {}

        with patch.object(m, 'fit_means', side_effect=predictor):
            residual, records = m.crossfit_residuals(frame, arrays)
        self.assertEqual(len(records), 8)
        for item, train in zip(records, calls):
            self.assertEqual(item['training_keys_sha256'], m.key_sha(train))
            ix = frame.participant_id.eq(item['participant_id']).to_numpy()
            expected = frame.rating_arousal.to_numpy()[ix] - train.rating_arousal.mean()
            for name in m.MEANS:
                np.testing.assert_array_equal(residual[name][ix], expected)

    def test_only_own10_and_exact_calibrated_missing_fallback(self):
        frame, _ = fixture()
        train, held = frame.iloc[16:].copy(), frame.iloc[:16].copy()
        raw = np.linspace(3, 7, len(held))
        reference = m.personal.old.fit_prior(train, train.rating_arousal.to_numpy() - 5, .1, True)
        joint, _ = m.personal.fit_prior(train, train.rating_arousal.to_numpy() - 5, reference, .1)
        bank = {}
        for i, name in enumerate(m.MEANS):
            available = np.ones(len(held), dtype=bool)
            available[12:] = False
            bank[name] = {'raw': raw + i * .2, 'reference': reference,
                'joint': joint, 'available': available}
        positions = np.r_[np.arange(5, 15), np.arange(5), 15]
        ordered = held.iloc[positions].reset_index(drop=True)
        poison = ordered.copy()
        poison.loc[10:, 'rating_arousal'] = np.nan
        actual, repeated = m.predictions(ordered, positions, bank), m.predictions(poison, positions, bank)
        for name in actual:
            np.testing.assert_array_equal(actual[name], repeated[name])
        for name, spec in m.MEANS.items():
            if spec is not None:
                missing = ~bank[name]['available'][positions][10:]
                for style in m.STYLES:
                    np.testing.assert_array_equal(actual[name + '__' + style][missing], actual['quality__' + style][missing])
        changed = poison.copy()
        changed.loc[:9, 'rating_arousal'] = 1.
        altered = m.predictions(changed, positions, bank)
        self.assertGreater(np.max(abs(actual['global_raw__half'] - altered['global_raw__half'])), .01)

    def test_training_only_imputation_and_scaling(self):
        x = np.arange(80, dtype=float).reshape(40, 2)
        x[0, 0] = np.nan
        people = np.repeat(np.arange(4), 10)
        y = np.linspace(-2, 2, len(x))
        valid = np.array([[1., 2.], [np.nan, 3.]])
        a, b = m.ridge_predictions(x, valid, y, people)
        aa, bb = m.ridge_predictions(x, np.r_[valid, [[1e15, -1e15]]], y, people)
        np.testing.assert_array_equal(a, aa)
        np.testing.assert_array_equal(b, bb[:2])

    def test_measured_interval_guard_masks_before_feature_normalization(self):
        values = np.arange(12, dtype=float).reshape(3, 4)
        original = values.copy()
        features, quality = m.guard_windows(values, np.ones(3), np.array([True, False, True]))
        self.assertTrue(np.isnan(features[1]).all())
        self.assertEqual(quality[1], 0.)
        np.testing.assert_array_equal(features[[0, 2]], original[[0, 2]])
        np.testing.assert_array_equal(values, original)
        with self.assertRaises(ValueError):
            m.guard_windows(values, np.ones(3), np.array([1, 0, 1]))


if __name__ == '__main__':
    unittest.main()
