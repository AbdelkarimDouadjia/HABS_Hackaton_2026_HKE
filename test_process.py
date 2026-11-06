"""Small scientific-contract checks; run with python -m unittest -q."""
import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from process import EEG_COLS, GSR_COLS, eeg_features, evaluate, gsr_features, paired_intervals, train_indices, to_250hz


class PilotChecks(unittest.TestCase):
    def test_nonstandard_rate_preserves_duration_and_peak(self):
        for fs in (999, 1000):
            signal = np.sin(2 * np.pi * 10 * np.arange(fs * 4) / fs)
            converted = to_250hz(signal, fs)
            self.assertEqual(len(converted), 1000)
            spectrum = abs(np.fft.rfft(converted))
            self.assertEqual(np.fft.rfftfreq(len(converted), 1 / 250)[spectrum.argmax()], 10)

    def test_event_pairing_ignores_unpaired_markers(self):
        self.assertEqual(paired_intervals([0, 10, 20, 30], ["10100", "10101", "noise", "10200"],
                                         {10100: 10101, 10200: 10201}), [(0., 10., 10100)])

    def test_flat_sensor_is_missing_and_ramp_is_usable(self):
        values, quality = gsr_features(np.ones(12000), 1000)
        self.assertEqual(quality, 0)
        self.assertTrue(np.isnan(values).all())
        values, quality = gsr_features(np.linspace(0, 1, 12000), 1000)
        self.assertEqual(quality, 1)
        self.assertTrue(np.isfinite(values).all())

    def test_alpha_feature_and_failed_eeg(self):
        time = np.arange(2500) / 250
        x = np.array([10 * np.sin(2 * np.pi * 10 * time + phase) for phase in (0., .3, .6)])
        values, quality = eeg_features(x, ["F3", "C3", "P3"])
        self.assertEqual(quality, 1)
        self.assertTrue((values.reshape(3, 3)[:, 1] > values.reshape(3, 3)[:, 0]).all())
        self.assertEqual(eeg_features(np.zeros_like(x), ["F3", "C3", "P3"])[1], 0)

    def test_joint_split_excludes_participant_and_video(self):
        trials = pd.DataFrame({"participant_id": ["A", "A", "B", "B", "C"],
                               "video": ["shared", "a", "shared", "b", "c"]})
        self.assertEqual(train_indices(trials, np.array([0, 1]), "participant_and_video").tolist(), [3, 4])
        self.assertEqual(train_indices(trials, np.array([0, 1]), "participant_and_video", ["B"]).tolist(), [3])

    def test_identical_evaluation_rows_and_missing_sensor_fallback(self):
        rng = np.random.default_rng(1)
        rows = []
        for person in range(4):
            for trial in range(20):
                rows.append({"participant_id": f"P{person}", "start_marker": 100 + trial,
                             "video": f"common{trial}" if trial < 5 else f"v{person}_{trial}",
                             "rating_arousal": rng.uniform(1, 9), "eeg_quality": 1., "gsr_quality": 1.,
                             **dict(zip(EEG_COLS + GSR_COLS, rng.normal(size=13)))})
        with contextlib.redirect_stdout(io.StringIO()):
            predictions, folds, summary = evaluate(pd.DataFrame(rows))
        self.assertEqual(len(predictions), 80 * 2 * 4 * 7)
        self.assertTrue(np.isfinite(summary.participant_macro_mae).all())
        failed = predictions.loc[predictions.missing_gsr_fraction == 1].pivot(
            index=["protocol", "participant_id", "start_marker"], columns="model", values="prediction")
        np.testing.assert_allclose(failed["EEG only"], failed["Quality-gated fusion"])
        self.assertEqual(folds.groupby(["protocol", "missing_gsr_fraction", "model"]).test_trials.sum().nunique(), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            followup, _, _ = evaluate(pd.DataFrame(rows), test_participants=["P3"], training_participants=["P0", "P1"])
        self.assertEqual(set(followup.participant_id), {"P3"})
        self.assertEqual(set(followup.loc[followup.protocol == "participant_only", "train_trials"]), {40})
        self.assertEqual(set(followup.loc[followup.protocol == "participant_and_video", "train_trials"]), {30})


if __name__ == "__main__":
    unittest.main()
