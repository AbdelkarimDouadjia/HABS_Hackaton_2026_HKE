"""Normalization and rating adaptation must not read held-out query ratings."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from improve_models import FEATURES, strict_training
from participant_study import CALIBRATION_N, calibrated, normalized, predict, select, query_mask


class ParticipantChecks(unittest.TestCase):
    def test_calibration_clips_cannot_reappear_in_queries(self):
        table = pd.DataFrame({"video": ["a", "b", "c", "d", "e", "f", "a", "g"]})
        self.assertEqual(query_mask(table).tolist(), [True, False, True])
    def fixture(self):
        rng = np.random.default_rng(7)
        rows = []
        for person in range(5):
            for trial in range(20):
                rows.append({**dict(zip(FEATURES["all"], rng.normal(size=len(FEATURES["all"])))),
                             "participant_id": str(person), "video": f"v{person}_{trial}",
                             "start_s": float(trial), "start_marker": trial, "rating_arousal": rng.integers(1, 10),
                             "eeg_quality": 1., "gsr_quality": 1.})
        return pd.DataFrame(rows)

    def test_normalization_is_label_free_and_affine_invariant(self):
        table = self.fixture()
        first = normalized(table, FEATURES["all"])
        changed = table.copy()
        changed["rating_arousal"] = -1000
        changed[FEATURES["eeg"]] = changed[FEATURES["eeg"]] * 4 + 9
        np.testing.assert_allclose(first, normalized(changed, FEATURES["all"]), atol=1e-12)
        np.testing.assert_array_equal(first[:, -2:], table[["eeg_quality", "gsr_quality"]])

    def test_missing_sensor_stays_missing_and_persons_are_independent(self):
        table = self.fixture()
        table.loc[table.participant_id == "0", FEATURES["gsr"]] = np.nan
        a = normalized(table, FEATURES["all"])
        self.assertTrue(np.isnan(a[:20, [FEATURES["all"].index(c) for c in FEATURES["gsr"]]]).all())
        table.loc[table.participant_id == "1", FEATURES["eeg"]] = 1000
        b = normalized(table, FEATURES["all"])
        np.testing.assert_allclose(a[:20], b[:20], equal_nan=True)

    def test_zero_rating_prediction_cannot_read_test_targets(self):
        frame = self.fixture()
        test = frame.loc[frame.participant_id == "4"].copy()
        train = strict_training(frame, test)
        changed = test.copy()
        changed.rating_arousal = -999
        for name in ("norm_all_100", "center_all_100", "z_all_100", "norm_gsr_100"):
            np.testing.assert_allclose(predict(name, train, test), predict(name, train, changed))

    def test_calibration_uses_only_first_five_and_shrinks(self):
        prediction = np.full(10, 4.)
        target = np.full(CALIBRATION_N, 6.)
        np.testing.assert_allclose(calibrated(prediction, target, 0), 6.)
        np.testing.assert_allclose(calibrated(prediction, target, 5), 5.)
        np.testing.assert_allclose(calibrated(prediction, target, 20), 4.4)
        with self.assertRaises(ValueError):
            calibrated(prediction, np.ones(6), 0)

    def test_outer_person_video_and_ratings_do_not_enter_inner_selection(self):
        frame = self.fixture()
        test = frame.loc[frame.participant_id == "4"].copy()
        train = strict_training(frame, test)
        with patch("participant_study.CANDIDATES", ["training_mean", "norm_all_100"]):
            a, b, scores = select(train)
            test.rating_arousal = -999
            aa, bb, scores2 = select(strict_training(frame, test))
        self.assertEqual((a, b), (aa, bb))
        pd.testing.assert_frame_equal(scores, scores2)
        self.assertNotIn("4", set(scores.validation_id))


if __name__ == "__main__":
    unittest.main()
