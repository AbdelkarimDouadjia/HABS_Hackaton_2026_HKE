"""Checks on made-up data with known answers. Run with: python -m unittest"""

import unittest

import numpy as np

from physiotrust import analysis, signals


class KnownAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        analysis.RESAMPLES = 200
        cls.clips, cls.rest = analysis.simulate(people=60, seed=3)
        cls.results = analysis.run_all(cls.clips, cls.rest)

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

    def test_reactions_without_personal_part_cannot_be_learned(self):
        self.assertAlmostEqual(self.results["new_person"]["reactions"]["own clips, 5 clips"]["value"], 0, delta=1)

    def test_scored_clips_never_change_what_is_learned(self):
        late = (self.clips.person == "S00") & (self.clips.groupby("person").cumcount() >= analysis.FIRST_SCORED)
        changed = self.clips.copy()
        changed.loc[late, signals.MEASURES] += 30
        _, before = analysis.prediction_errors(self.clips)
        _, after = analysis.prediction_errors(changed)
        for k in analysis.BUDGETS:
            # equal up to the rounding of 32-bit sums, after a shift of 30
            np.testing.assert_allclose(before["own clips", k][0], after["own clips", k][0], rtol=0, atol=1e-5)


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

    def test_breathing_depth_follows_the_size_of_the_breath(self):
        t = np.arange(120_000) / 1000
        small, large = (signals.breathing_depth(size * np.sin(2 * np.pi * 0.25 * t), 1000) for size in (100, 200))
        self.assertAlmostEqual(np.median(large - small), np.log(2), delta=0.02)

    def test_skin_signal_off_the_scale_is_missing(self):
        self.assertTrue(np.isnan(signals.skin_conductance(np.full(4000, 5e6), 1000)).all())


if __name__ == "__main__":
    unittest.main()
