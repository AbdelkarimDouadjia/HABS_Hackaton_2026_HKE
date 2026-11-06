"""Scientific-contract tests for richer features and nested selection."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from enhanced_features import EEG_EXTRA, GSR_EXTRA, expanded_eeg, expanded_gsr
from improve_models import CANDIDATES, FEATURES, mask_gsr, predict, select, strict_training
from process import EEG_COLS, GSR_COLS
from check_model_results import participant_median


class ImprovedChecks(unittest.TestCase):
    def test_participant_balanced_median_and_tied_interval(self):
        table = pd.DataFrame({"participant_id": ["A", "A", "A", "B"], "rating_arousal": [1., 1., 1., 9.]})
        self.assertEqual(participant_median(table), 5.)
        table.loc[4] = ["C", 7.]
        self.assertEqual(participant_median(table), 7.)

    def fixture(self):
        rng = np.random.default_rng(2)
        rows = []
        columns = FEATURES["all"]
        for person in range(5):
            for trial in range(20):
                rows.append({**dict(zip(columns, rng.normal(size=len(columns)))),
                             "participant_id": f"P{person}", "start_marker": trial,
                             "video": "shared" if trial < 2 else f"v{person}_{trial}",
                             "rating_arousal": rng.integers(1, 10), "eeg_quality": 1., "gsr_quality": 1.})
        return pd.DataFrame(rows)

    def test_baseline_relative_power_detects_amplitude_change(self):
        time = np.arange(3000) / 250
        names = ["F3", "F4", "C3", "C4", "P3", "P4"]
        wave = np.array([10 * np.sin(2 * np.pi * 10 * time + p) for p in np.arange(6) * .4])
        first = expanded_eeg(wave, names)
        wave[:, 500:] *= 2
        second = expanded_eeg(wave, names)
        alpha = EEG_EXTRA.index("spectral_frontal_2_change")
        self.assertAlmostEqual(second[alpha] - first[alpha], np.log10(4), places=5)
        self.assertEqual(len(second), len(EEG_EXTRA))
        self.assertTrue(np.isfinite(second).all())
        self.assertTrue(np.isnan(expanded_eeg(np.zeros_like(wave), names)).all())

    def test_gsr_missing_and_resampling(self):
        self.assertTrue(np.isnan(expanded_gsr(np.ones(12000), 1000)).all())
        feature = expanded_gsr(np.linspace(0, 1, 12 * 998), 998)
        self.assertEqual(len(feature), len(GSR_EXTRA))
        self.assertTrue(np.isfinite(feature).all())

    def test_nested_splits_exclude_outer_and_inner_videos(self):
        frame = self.fixture()
        test = frame.loc[frame.participant_id == "P4"]
        pool = strict_training(frame, test)
        for person in pool.participant_id.unique():
            inner_valid = pool.loc[pool.participant_id == person]
            train = strict_training(pool, inner_valid)
            self.assertFalse(set(train.video) & set(test.video))
            self.assertFalse(set(train.video) & set(inner_valid.video))
            self.assertNotIn("P4", set(train.participant_id))
        with patch("improve_models.CANDIDATES", ["median", "all_ridge_100"]):
            chosen, scores = select(pool)
            changed_test = test.copy()
            changed_test["rating_arousal"] = 99
            chosen2, scores2 = select(strict_training(frame, changed_test))
        self.assertEqual(chosen, chosen2)
        pd.testing.assert_frame_equal(scores, scores2)

    def test_candidate_predictions_and_label_free_masks(self):
        frame = self.fixture()
        test = frame.loc[frame.participant_id == "P4"]
        train = strict_training(frame, test)
        for name in CANDIDATES + ["old_gated", "old_eeg"]:
            result = predict(name, train, test)
            self.assertTrue(np.isfinite(result).all(), name)
            self.assertTrue(((result >= 1) & (result <= 9)).all(), name)
        masked = mask_gsr(test, 1)
        self.assertTrue(masked[GSR_COLS + GSR_EXTRA].isna().all().all())
        pd.testing.assert_frame_equal(masked[EEG_COLS], test[EEG_COLS])
        np.testing.assert_allclose(predict("old_gated", train, masked), predict("old_eeg", train, masked))
        changed = test.copy()
        changed["rating_arousal"] = 100
        pd.testing.assert_frame_equal(mask_gsr(test, .5)[GSR_COLS], mask_gsr(changed, .5)[GSR_COLS])

    def test_prediction_does_not_fit_preprocessing_on_test_batch(self):
        frame = self.fixture()
        test = frame.loc[frame.participant_id == "P4"].copy()
        train = strict_training(frame, test)
        test.loc[test.index[0], FEATURES["all"][:5]] = np.nan
        first = predict("all_ridge_100", train, test.iloc[:1])[0]
        test.loc[test.index[1:], FEATURES["all"]] = 1e9
        test["rating_arousal"] = -999
        batched = predict("all_ridge_100", train, test)[0]
        self.assertAlmostEqual(first, batched, places=10)


if __name__ == "__main__":
    unittest.main()
