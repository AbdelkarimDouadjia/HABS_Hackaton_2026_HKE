"""Tests for decision_math.py (Workstream B). Run with: python -B -m unittest discover -s <this dir> -v"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_math as M  # noqa: E402


class Counterexample(unittest.TestCase):
    def test_rc_reverses_r0_with_fitted_fold0_coefficients(self):
        w = M.witness()
        self.assertLess(w["eta_R0"], 0)
        self.assertGreater(w["eta_RC"], 0)
        self.assertTrue(w["opposite_signs"])
        lo, hi = w["reversal_interval_z_pop_at_this_z_pos"]
        self.assertTrue(lo < -0.01 < hi)

    def test_reversal_possible_even_at_alpha_one(self):
        # The fitted stimulus and position coefficients have different ratios, so reversal needs no alpha != 1.
        lo, hi = M.reversal_interval(-3.0, 1.0)
        self.assertLess(lo, hi)
        z = 0.5 * (lo + hi)
        self.assertNotEqual(np.sign(M.eta_r0(z, -3.0)), np.sign(M.eta_rc(z, -3.0, 1.0)))

    def test_no_reversal_without_position_term(self):
        for zp in (-1, -1e-3, 1e-3, 1):
            for al in (0.3, 0.79, 1.0, 2.3):
                self.assertEqual(np.sign(M.eta_r0(zp, 0.0)), np.sign(M.eta_rc(zp, 0.0, al)))


class DirectionPreservingConfidence(unittest.TestCase):
    def test_sign_preserved_positive_negative_zero(self):
        rng = np.random.default_rng(0)
        eta = np.concatenate([rng.normal(0, 3, 5000), [0.0, -0.0, 1e-300, -1e-300, 50, -50]])
        for a in (-5.0, -0.69, 0.0, 0.33, 5.0):
            e = M.eta_conf(eta, a)
            self.assertTrue(np.array_equal(np.sign(e), np.sign(eta)))
            self.assertTrue(np.all(e[eta == 0] == 0))

    def test_accuracy_identical_and_logloss_free(self):
        rng = np.random.default_rng(1)
        eta = rng.normal(0, 1, 20000)
        y = rng.choice([0.0, 0.5, 1.0], size=eta.size, p=[.49, .02, .49])
        eta[:100] = 0.0  # explicit prediction ties
        w = np.full(eta.size, 1 / eta.size)
        p_ref, p_conf = M.sigmoid(eta), M.sigmoid(M.eta_conf(eta, 0.7))
        d = M.decompose(p_conf, p_ref, y, w)
        self.assertEqual(d["reversal_share"], 0.0)
        self.assertEqual(d["tie_to_correct"] + d["tie_to_wrong"] + d["correct_to_tie"] + d["wrong_to_tie"], 0.0)
        self.assertAlmostEqual(d["delta_accuracy"], 0.0, places=15)
        self.assertAlmostEqual(d["ll_reduction_changed_decision"], 0.0, places=15)
        self.assertNotAlmostEqual(d["ll_reduction"], 0.0, places=4)  # confidence changes the proper score

    def test_conf_changes_abstention_utility_without_reversal(self):
        rng = np.random.default_rng(2)
        eta = rng.normal(0, 1, 20000)
        y = (rng.random(eta.size) < M.sigmoid(1.5 * eta)).astype(float)
        w = np.full(eta.size, 1 / eta.size)
        t = M.abstention_transitions(M.sigmoid(M.eta_conf(eta, math.log(1.5))), M.sigmoid(eta), y, w)
        self.assertEqual(t["both_act_reversed"]["share"], 0.0)
        self.assertGreater(t["abstain_to_act"]["share"], 0.0)
        self.assertNotAlmostEqual(t["total_loss_reduction"], 0.0, places=4)


class DecompositionIdentity(unittest.TestCase):
    def test_identity_with_outcome_and_prediction_ties(self):
        rng = np.random.default_rng(3)
        n = 50000
        y = rng.choice([0.0, 0.5, 1.0], size=n, p=[.45, .1, .45])
        p_old = M.sigmoid(rng.normal(0, 1, n))
        p_new = M.sigmoid(rng.normal(0, 1, n))
        p_old[rng.random(n) < .05] = 0.5
        p_new[rng.random(n) < .05] = 0.5
        w = rng.random(n)
        w /= w.sum()
        d = M.decompose(p_new, p_old, y, w)
        self.assertAlmostEqual(d["identity_residual"], 0.0, places=12)
        self.assertAlmostEqual(d["ll_reduction"], d["ll_reduction_changed_decision"] + d["ll_reduction_unchanged_decision"],
                               places=12)
        self.assertGreater(d["tie_to_correct"] + d["wrong_to_tie"], 0.0)

    def test_strict_identity_without_prediction_ties(self):
        rng = np.random.default_rng(4)
        n = 30000
        y = rng.choice([0.0, 0.5, 1.0], size=n, p=[.49, .02, .49])
        p_old, p_new = M.sigmoid(rng.normal(0, 1, n)), M.sigmoid(rng.normal(0, 1, n))
        w = np.full(n, 1 / n)
        d = M.decompose(p_new, p_old, y, w)
        self.assertAlmostEqual(d["delta_accuracy"], d["correct_reversal"] - d["incorrect_reversal"], places=12)

    def test_e25c_committed_aggregates_satisfy_identity(self):
        import json
        res = Path(__file__).resolve().parents[2] / "e25c" / "E25C_PART_L_RESULTS.json"
        a = json.loads(res.read_text(encoding="utf-8"))["analysis"]
        c = M.e25c_aggregate_check(a["decision_changes"], a["contrasts"]["RT_vs_RC:acc"]["mean"],
                                   a["contrasts"]["RT_vs_RC:ll_reduction"]["mean"])
        self.assertLess(abs(c["accuracy_identity_residual"]), 1e-15)
        self.assertLess(abs(c["ll_identity_residual"]), 1e-15)
        self.assertAlmostEqual(c["share_ll_gain_on_unchanged_pairs"], 0.7759, places=3)


if __name__ == "__main__":
    unittest.main()
