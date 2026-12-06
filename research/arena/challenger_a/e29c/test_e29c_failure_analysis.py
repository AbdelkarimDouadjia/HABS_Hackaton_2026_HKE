"""Tests for the E29C post hoc failure analysis (SYNTHETIC; derived). Run from the worktree root:
  python -B -m unittest discover -s research/arena/challenger_a/e29c -p test_e29c_failure_analysis.py -v
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e29c_failure_analysis as FA  # noqa: E402
import e29c_witness as W  # noqa: E402
from physiotrust import reference_stability as rs  # noqa: E402

TOL = 1e-9


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(b))


class TestMismatchRecompute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = json.loads((HERE / "E29C_RESULTS.json").read_text(encoding="utf-8"))
        cls.rec = {(w, a): FA.recompute_mismatch(w, a) for w, a in FA.MISMATCHES}

    def test_frozen_record_unchanged(self):
        self.assertEqual(self.stored["frozen_sha256"], W.freeze_sha256())
        got = {(m["witness"], m["arm"]): (m["expected"], m["observed"]) for m in self.stored["prediction_mismatches"]}
        self.assertEqual(got, {("W2_SCALE", "ROBUST"): (["harmful"], "degraded"),
                               ("W5_DISTRIBUTION", "ROBUST"): (["degraded"], "robust")})

    def test_numbers_equal_stored_results(self):
        for (w, a), r in self.rec.items():
            res = self.stored["results"][w]
            self.assertTrue(close(r["E_rmse"], res[a]["rmse"]), (w, a))
            self.assertTrue(close(r["G_rmse_global"], res["GLOBAL"]["rmse"]), (w, a))
            self.assertTrue(close(r["E0_rmse_clean"], self.stored["results"]["W0_CLEAN"][a]["rmse"]), (w, a))
            self.assertEqual(r["observed"], self.stored["labels"][w][a])
            self.assertEqual(r["observed_via_score"], r["observed"])
            for x, y in zip(r["boot95_rmse_minus_global"], res[a]["rmse_minus_global_boot95"]):
                self.assertTrue(close(x, y))

    def test_predictions_remain_not_met_and_boundaries(self):
        w2, w5 = self.rec[("W2_SCALE", "ROBUST")], self.rec[("W5_DISTRIBUTION", "ROBUST")]
        self.assertFalse(w2["prediction_met"])
        self.assertFalse(w5["prediction_met"])
        self.assertLess(w2["E_rmse"], w2["harmful_threshold_1.05G"])       # short of "harmful"
        self.assertGreater(w2["E_rmse"], w2["degraded_threshold_1.25E0"])  # above "degraded"
        self.assertLess(w5["E_rmse"], w5["degraded_threshold_1.25E0"])     # short of "degraded"

    def test_generated_json_matches_recompute(self):
        path = HERE / "E29C_FAILURE_ANALYSIS.json"
        if not path.exists():
            self.skipTest("E29C_FAILURE_ANALYSIS.json not generated yet")
        out = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(out["evidence_class"], "synthetic")
        self.assertIn("NOT MET", out["status"])
        for m in out["mismatches"]:
            r = self.rec[(m["witness"], m["arm"])]
            for k in ("E_rmse", "E0_rmse_clean", "G_rmse_global", "harmful_threshold_1.05G",
                      "degraded_threshold_1.25E0"):
                self.assertTrue(close(m[k], r[k]), k)
            self.assertFalse(m["prediction_met"])


class TestObservationalEquivalence(unittest.TestCase):
    def test_pairs_identical_support_and_outputs_different_targets(self):
        for name, fn in FA.PAIRS.items():
            a, b = fn()
            self.assertTrue(np.array_equal(a.support, b.support), name)
            self.assertEqual(a.support.tobytes(), b.support.tobytes(), name)
            self.assertEqual(FA.support_rules(a.support), FA.support_rules(b.support), name)
            self.assertNotEqual(a.target, b.target, name)

    def test_every_rule_pays_at_least_the_bound(self):
        for name, fn in FA.PAIRS.items():
            a, b = fn()
            d = b.target - a.target
            out = FA.support_rules(a.support)
            for rule in ("PERSONAL", "ROBUST", "GATED", "GLOBAL"):
                t = out[rule]
                self.assertGreaterEqual(max((t - a.target) ** 2, (t - b.target) ** 2), d * d / 4 - 1e-15)
                self.assertGreaterEqual(max(abs(t - a.target), abs(t - b.target)), abs(d) / 2 - 1e-15)

    def test_contamination_vs_genuine_reverses_estimator_ranking_on_one_vector(self):
        a, b = FA.pair_contamination_vs_heavy_tail()
        out = FA.support_rules(a.support)
        self.assertLess(abs(out["ROBUST"] - a.target), abs(out["PERSONAL"] - a.target))   # artefact story
        self.assertLess(abs(out["PERSONAL"] - b.target), abs(out["ROBUST"] - b.target))   # genuine story

    def test_law_version_of_contamination_pair(self):
        a, b = FA.pair_contamination_vs_heavy_tail(force_one=False)
        self.assertTrue(np.array_equal(a.support, b.support))
        self.assertAlmostEqual(b.target - a.target, FA.P_EXC * FA.A_EXC, places=12)


class TestTwoPointBound(unittest.TestCase):
    def test_positive_and_matches_direct_computation(self):
        for d, sq in ((1.0, 1.0), (0.8, 0.5), (0.3, 2.0)):
            lb = FA.two_point_bounds(d, sigma_q=sq)
            self.assertGreater(lb["squared"], 0)
            self.assertGreater(lb["absolute"], 0)
            self.assertGreater(lb["absolute_noisy_query"], 0)
            dm = FA.direct_minimax(0.1, 0.1 + d, sigma_q=sq)
            self.assertTrue(close(dm["squared"], lb["squared"], 1e-9))
            self.assertTrue(close(dm["absolute"], lb["absolute"], 1e-9))
            self.assertTrue(close(dm["absolute_noisy_query_at_midpoint_quad"], lb["absolute_noisy_query"], 1e-8))
            self.assertAlmostEqual(dm["argmin_squared"], 0.1 + d / 2, places=9)

    def test_closed_form_g_equals_quadrature(self):
        for u in (-2.0, -0.4, 0.0, 0.15, 0.5, 3.0):
            for s in (0.5, 1.0, 2.0):
                self.assertTrue(close(FA.g_abs_regret(u, s), FA.g_abs_regret_quad(u, s), 1e-8), (u, s))

    def test_pointwise_inequalities_behind_the_bound(self):
        d = 0.7
        for t in np.linspace(-3, 3, 601):
            self.assertGreaterEqual((t - 0) ** 2 + (t - d) ** 2, d * d / 2 - 1e-12)
            self.assertGreaterEqual(FA.g_abs_regret(t, 1.0) + FA.g_abs_regret(t - d, 1.0),
                                    2 * FA.g_abs_regret(d / 2, 1.0) - 1e-12)

    def test_tv_discount(self):
        self.assertAlmostEqual(FA.two_point_bounds(2.0, tv=0.25)["squared"], 0.75, places=12)


class TestSafeguards(unittest.TestCase):
    def test_envelope_stays_narrow_under_coherent_shift(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            v = rng.normal(0, 1, 10)
            res = FA.coherent_shift_envelope(v, deltas=(0.0, 1.0, 5.0, 25.0))
            w0 = res["rows"][0]["PERSONAL_width"]
            for r in res["rows"]:
                d = r["delta"]
                self.assertLessEqual(r["PERSONAL_width"], w0 + abs(d) * res["normal_width_slope_bound"] + 1e-12)
                self.assertLessEqual(r["ROBUST_width"], 2 * 1 / FA.LAM + 1e-12)      # deletion of 1: <= 2/lam
                self.assertEqual(r["gate_open"], res["rows"][0]["gate_open"])          # translation invariant
                moved = r["PERSONAL_estimate"] - res["rows"][0]["PERSONAL_estimate"]
                self.assertAlmostEqual(moved, 10 * d / 15, places=9)                  # the shift goes through
            self.assertLess(res["rows"][2]["PERSONAL_width"], 0.25 * 10 * 5 / 15 + w0)   # narrow vs the shift

    def test_envelope_contains_clean_subset_estimate(self):
        rng = np.random.default_rng(12)
        for _ in range(100):
            v = rng.normal(0, 1, 10)
            u = v.copy()
            u[:2] = rng.normal(0, 50, 2)                                              # 2 corrupted values
            for kind, lam in (("normal", FA.KAPPA), ("laplace", FA.LAM)):
                env = rs.envelope(u, 2, prior=0.0, lam=lam, kind=kind)
                clean = rs.estimate(v[2:], prior=0.0, lam=lam, kind=kind)
                self.assertTrue(env.lower - 1e-12 <= clean <= env.upper + 1e-12)

    def test_witness_scale_w1_invisible_to_support_dispersion(self):
        s0, s1 = FA.support_signature(FA.cube("W0_CLEAN")), FA.support_signature(FA.cube("W1_LOCATION"))
        for k in ("median_s_mad", "median_sd_over_s_mad", "median_max_dev_over_s_mad"):
            self.assertTrue(close(s0[k], s1[k], 1e-9), k)
        self.assertAlmostEqual(s1["mean_support_median"] - s0["mean_support_median"], 1.0, places=9)

    def test_robust_replacement_bound(self):
        r = FA.replacement_bound_check(trials=500)
        self.assertLessEqual(r["worst_observed_ROBUST_shift"], r["bound_2k_over_lam"] + 1e-12)
        self.assertGreater(r["worst_observed_PERSONAL_shift"], r["bound_2k_over_lam"])


if __name__ == "__main__":
    unittest.main()
