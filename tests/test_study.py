"""Checks on made-up data with known answers. Run with: python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from physiotrust import analysis, signals


class KnownAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        analysis.RESAMPLES = 200
        cls.clips, _ = analysis.simulate(people=60, seed=3)
        cls.results = {"pairs": analysis.compare_pairs(cls.clips), "new_person": analysis.learn_new_person(cls.clips)}

    def test_variance_shares_are_recovered(self):
        shares = self.results["pairs"]["variance_percent"]
        levels = np.mean([shares[m]["person"]["value"] for m in signals.MEASURES[:4]])
        reactions = np.mean([shares[m]["person"]["value"] for m in signals.MEASURES[4:]])
        self.assertAlmostEqual(levels, 60, delta=8)
        self.assertAlmostEqual(reactions, 2, delta=3)

    def test_own_clips_help_and_someone_elses_do_not(self):
        levels = self.results["new_person"]["levels"]
        self.assertGreater(levels["own clips, 5 clips"]["low"], 15)
        self.assertLess(levels["somebody else's clips, 5 clips"]["high"], 0)
        self.assertAlmostEqual(levels["everybody else's first clips, 5 clips"]["value"], 0, delta=2)

    def test_reactions_with_a_tiny_personal_part_are_barely_learned(self):
        self.assertAlmostEqual(self.results["new_person"]["reactions"]["own clips, 5 clips"]["value"], 0, delta=1)

    def test_scored_clips_never_change_what_is_learned(self):
        late = (self.clips.person == "S00") & (self.clips.groupby("person").cumcount() >= analysis.FIRST_SCORED)
        changed = self.clips.copy()
        changed.loc[late, signals.MEASURES] += 30
        _, before = analysis.prediction_errors(self.clips)
        _, after = analysis.prediction_errors(changed)
        for k in analysis.BUDGETS:
            np.testing.assert_allclose(before["own clips", k][0], after["own clips", k][0], rtol=1e-9)

    def test_a_campaign_with_one_person_does_not_count_as_zero_difference(self):
        alone = self.clips.person == "S00"
        clips = self.clips.assign(campaign=np.where(alone, "4", "2"))
        together = analysis.compare_pairs(clips[~alone])["distance_percent"]["levels"]
        with_one = analysis.compare_pairs(clips)["distance_percent"]["levels"]
        for kind in ("same video", "other person, other video"):
            self.assertAlmostEqual(together[kind]["value"], with_one[kind]["value"], delta=1)


class Signals(unittest.TestCase):
    def test_heart_rate_ignores_the_smaller_second_wave(self):
        rate, seconds, beat = 1000, 120, 0.8
        t = np.arange(rate * seconds) / rate
        ecg = np.zeros_like(t)
        for start in np.arange(0.5, seconds - 1, beat):
            ecg += np.exp(-((t - start) / 0.012) ** 2) + 0.25 * np.exp(-((t - start - 0.3) / 0.03) ** 2)
        curve = signals.heart_rate(ecg, rate)
        self.assertAlmostEqual(np.nanmedian(curve), 60 / beat, delta=1)

    def test_alpha_share_rises_with_a_ten_hertz_rhythm(self):
        rng = np.random.default_rng(0)
        t = np.arange(20_000) / 1000
        noise = [np.repeat(rng.normal(0, 5, 4000), 5) for _ in range(4)]
        with_alpha = [x + 20 * np.sin(2 * np.pi * 10 * t) for x in noise]
        self.assertGreater(np.nanmean(signals.alpha_share(with_alpha, 1000)),
                           np.nanmean(signals.alpha_share(noise, 1000)) + 3)

    def test_a_sensor_without_signal_is_missing(self):
        rng = np.random.default_rng(0)
        channels = [np.repeat(rng.normal(0, 5, 4000), 5) for _ in range(4)]
        for x in channels:
            x[8000:11000] = 0                                   # three seconds without signal
        curve = signals.alpha_share(channels, 1000)
        self.assertFalse(np.isinf(curve).any())
        self.assertTrue(np.isnan(curve[36:40]).all())
        self.assertTrue(np.isnan(signals.breathing_depth(np.full(60_000, 7.0), 1000)).all())

    def test_breathing_depth_follows_the_size_of_the_breath(self):
        t = np.arange(120_000) / 1000
        small, large = (signals.breathing_depth(size * np.sin(2 * np.pi * 0.25 * t), 1000) for size in (100, 200))
        self.assertAlmostEqual(np.median(large - small), np.log(2), delta=0.02)

    def test_skin_signal_off_the_scale_is_missing(self):
        self.assertTrue(np.isnan(signals.skin_conductance(np.full(4000, 5e6), 1000)).all())

    def test_a_dataset_without_recordings_stops_with_a_clear_message(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "labels_train.csv").write_text(
                "participant_id,cohort,day,rating_arousal,rating_valence\nsomeone,2,1,5,5\n")
            with self.assertRaisesRegex(SystemExit, "no matching first-session recording"):
                signals.measure_dataset(folder)


if __name__ == "__main__":
    unittest.main()
