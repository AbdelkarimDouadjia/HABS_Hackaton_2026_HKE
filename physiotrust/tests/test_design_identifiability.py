"""Known-truth tests for the ECLIPSE identification and design tools (synthetic only)."""
from __future__ import annotations

import unittest
import warnings

import numpy as np

from physiotrust.design import identifiability as ID, synthetic_worlds as W


def _latent(world, estimator="ols", seed=3, boot=150):
    sessions, truth = W.simulate(world, n_people=100, trials=50, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return ID.latent_stability(W.slopes(sessions, 100, estimator), boot=boot, seed=seed), truth


class SlopeInformation(unittest.TestCase):
    def test_ar1_slope_variance_matches_monte_carlo(self):
        rng = np.random.default_rng(1)
        a, phi, n = rng.normal(size=40), 0.6, 20000
        z = rng.normal(size=(n, 40))
        e = np.empty_like(z)
        e[:, 0] = z[:, 0]
        for t in range(1, 40):
            e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi ** 2) * z[:, t]
        c = a - a.mean()
        mc = np.var(e @ c / (c @ c))
        self.assertAlmostEqual(ID.ols_slope_variance(a, ar1=phi) / mc, 1.0, delta=0.04)
        self.assertAlmostEqual(ID.ols_slope_variance(a), 1.0 / (c @ c))

    def test_selection_uses_only_the_stimulus_property_and_extremes_add_information(self):
        rng = np.random.default_rng(2)
        A, th = W.inventory(rng)
        ext = ID.select_videos(A, th, 50, "extreme", theme_cap=2)
        uni = ID.select_videos(A, th, 50, "uniform", rng=np.random.default_rng(3))
        self.assertEqual(len(set(ext.tolist())), 50)
        self.assertGreater(np.var(A[ext]), 1.8 * np.var(A[uni]))
        tot, wit = ID.within_theme_information(A[ext], th[ext])
        self.assertLess(wit / tot, 0.05)  # extremes deepen the theme confound when A is a theme property

    def test_trials_for_reliability_inverts_the_reliability_formula(self):
        n = ID.trials_for_reliability(0.8, 0.2, 1.0, 1.0)
        self.assertAlmostEqual(ID.half_reliability(0.2, 1.0, n * 1.0), 0.8)


class LatentStability(unittest.TestCase):
    def test_recovers_stable_reactivity_that_raw_correlation_attenuates(self):
        ls, truth = _latent(W.WORLDS["stable_reactivity"])
        self.assertEqual(ls["status"], "estimated_under_parallel_replicates")
        self.assertLess(abs(ls["ratio"] - truth), 0.15)

    def test_fails_closed_without_individual_reactivity(self):
        ls, truth = _latent(W.WORLDS["no_individual_reactivity"])
        self.assertIsNone(truth)
        self.assertEqual(ls["status"], "insufficient_within_day_covariance")
        self.assertEqual(ls["ratio_ci95"], [None, None])

    def test_session_changing_reactivity_is_not_called_stable(self):
        ls, truth = _latent(W.WORLDS["session_changing_reactivity"])
        self.assertEqual(truth, 0.0)
        self.assertLess(ls["ratio"], 0.3)

    def test_persistent_gain_mimics_stable_reactivity_unless_referenced(self):
        ols, _ = _latent(W.WORLDS["persistent_gain_only"])
        self.assertGreater(ols["ratio"], 0.8)  # the identification failure, reproduced on purpose
        ref, _ = _latent(W.WORLDS["persistent_gain_only"], "gain_reference")
        self.assertTrue(ref["status"] == "insufficient_within_day_covariance" or ref["ratio"] < 0.5)

    def test_affinity_tied_to_theme_arousal_mimics_reactivity(self):
        ls, truth = _latent(W.WORLDS["affinity_tied_to_theme_arousal"])
        self.assertIsNone(truth)  # no reactivity differences at all
        self.assertEqual(ls["status"], "estimated_under_parallel_replicates")  # the confound, reproduced on purpose
        self.assertGreater(ls["ratio"], 0.6)

    def test_e18_form_matches_campaign_definition(self):
        rng = np.random.default_rng(5)
        h = rng.normal(size=(60, 2, 2)) + rng.normal(size=(60, 1, 1))
        c = h - h.mean(axis=0, keepdims=True)
        st = ID.replicate_stats(h)
        self.assertAlmostEqual(st["r_within"], np.corrcoef(np.r_[c[:, 0, 0], c[:, 1, 0]], np.r_[c[:, 0, 1], c[:, 1, 1]])[0, 1])
        self.assertAlmostEqual(st["r_cross"], np.corrcoef(np.r_[c[:, 0, 0], c[:, 0, 1]], np.r_[c[:, 1, 1], c[:, 1, 0]])[0, 1])

    def test_negative_within_day_covariance_is_not_clipped(self):
        h = np.random.default_rng(4).normal(size=(80, 2, 2))
        h[:, :, 1] = -h[:, :, 0] + 0.1 * h[:, :, 1]
        ls = ID.latent_stability(h, boot=50)
        self.assertEqual(ls["status"], "insufficient_within_day_covariance")
        self.assertLess(ls["r_within"], 0)
        self.assertTrue(np.isnan(ID.latent_region(-0.2, 0.1, 0.0, 0.0)))


class Identification(unittest.TestCase):
    def test_habs_design_accounting(self):
        d = ID.identification({"sessions_per_person": 2, "gain_reference": False, "repeated_videos": False,
                               "within_theme_share": 0.039, "noise_scale_persistent": None})
        self.assertEqual(d["population_reactivity"][0], "identified")
        self.assertEqual(d["latent_stability"][0], "identified_under_assumption")
        self.assertEqual(d["reactivity_vs_gain"][0], "not_identified")
        self.assertEqual(d["reactivity_vs_theme_affinity"][0], "identified_under_assumption")  # weak, not absent
        self.assertIn("x26", d["reactivity_vs_theme_affinity"][1])
        self.assertEqual(d["person_x_video_response"][0], "not_identified")

    def test_design_additions_resolve_only_their_own_ambiguity(self):
        base = {"sessions_per_person": 2, "within_theme_share": 0.039}
        self.assertEqual(ID.identification(base | {"gain_reference": True})["reactivity_vs_gain"][0], "identified")
        more = ID.identification(base | {"sessions_per_person": 3})
        self.assertEqual(more["reactivity_vs_gain"][0], "not_identified")  # more sessions do not resolve gain
        self.assertEqual(more["reactivity_vs_theme_affinity"][0], "identified_under_assumption")
        self.assertEqual(ID.identification(base | {"within_theme_share": 0.4})["reactivity_vs_theme_affinity"][0],
                         "identified")
        self.assertEqual(ID.identification(base | {"repeated_videos": True})["person_x_video_response"][0],
                         "identified_under_assumption")


if __name__ == "__main__":
    unittest.main()
