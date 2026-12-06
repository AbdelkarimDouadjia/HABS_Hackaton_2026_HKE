"""Tests for the DOMINION mathematics and the descriptive E30C regret analysis (run from the repository root)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import math_witnesses as MW  # noqa: E402
import regret_analysis as RA  # noqa: E402

from physiotrust import reference_stability as RS  # noqa: E402


class TestCoherentShift(unittest.TestCase):
    def test_counterexample_width_changes(self):
        w = MW.w1_counterexample()
        self.assertEqual(w["width_before"], 0.0)
        self.assertAlmostEqual(w["width_after"], 1 / 18, places=12)
        self.assertAlmostEqual(w["full_estimate"], 0.5, places=12)
        self.assertAlmostEqual(w["one_deletion_estimate"], 4 / 9, places=12)

    def test_constant_support_closed_form(self):
        for n in (1, 2, 5, 9):
            for lam in (0.0, 0.5, 5.0, 40.0):
                for D in (1, 2, 4):
                    got, want = MW.w2_constant_support(n, lam, 1.7, -0.3, D)
                    self.assertAlmostEqual(got, want, places=12, msg=(n, lam, D))

    def test_no_shrinkage_means_translation_invariance(self):
        got, want = MW.w2_constant_support(5, 0.0, 3.0, 0.0, 2)
        self.assertEqual(want, 0.0)
        self.assertAlmostEqual(got, 0.0, places=12)

    def test_fixed_prior_shift_bound_all_rules(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            v = rng.normal(0, 1.5, rng.integers(1, 8))
            for kind in RS.KINDS:
                for b in (1, 2):
                    dlt = float(rng.normal(0, 2))
                    dw, bound = MW.w3_shift_change(v, b, float(rng.normal()), float(rng.uniform(0.2, 8)), kind, dlt)
                    self.assertLessEqual(dw, bound + 1e-9, (kind, b))

    def test_joint_translation_is_exact(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            v = rng.normal(0, 1, rng.integers(1, 7))
            for kind in RS.KINDS:
                dw, dl, du = MW.w4_joint_translation(v, 2, float(rng.normal()), 3.0, kind, float(rng.normal(0, 3)))
                for x in (dw, dl, du):
                    self.assertAlmostEqual(x, 0.0, places=7, msg=kind)

    def test_per_d_widths_invariant_for_normal(self):
        rng = np.random.default_rng(3)
        for _ in range(100):
            v = rng.normal(0, 1, rng.integers(2, 7))
            self.assertLess(MW.w5_per_d_widths(v, 3, 0.4, 5.0, float(rng.normal(0, 4))), 1e-12)

    def test_laplace_width_moves_under_fixed_prior_shift(self):
        rep = MW.report()["W3_max_width_change_per_unit_shift_lam2"]
        self.assertEqual(rep["zero"], 0.0)
        self.assertGreater(rep["laplace"], 0.1)


class TestPhysicalSlot(unittest.TestCase):
    def test_e30c_spike_is_not_one_physical_clip_under_missingness(self):
        w = MW.w6_physical_slot()
        self.assertEqual(w["changed_cells_(clip_row,coordinate)"], [(0, 0), (1, 1)])
        self.assertFalse(w["single_physical_clip"])


class TestDecisionTheory(unittest.TestCase):
    def test_minimax_identity(self):
        rng = np.random.default_rng(4)
        for _ in range(50):
            R = rng.uniform(0.9, 1.3, (int(rng.integers(2, 6)), int(rng.integers(2, 8))))
            sup, mx = MW.w7_minimax_identity(R, 0)
            self.assertAlmostEqual(sup, mx, places=12)  # attained at a vertex
        R = RA.load()
        a = R["E30C"]["analysis"]["mae_equal_modality"]
        M = np.array([[a[e][x] for x in a["CLEAN"]] for e in RA.CONDITIONS])
        for k in range(M.shape[1]):
            sup, mx = MW.w7_minimax_identity(M, k)
            self.assertAlmostEqual(sup, mx, places=12)

    def test_convex_bound(self):
        rng = np.random.default_rng(5)
        for _ in range(100):
            q, A = int(rng.integers(3, 40)), int(rng.integers(2, 5))
            lhs, rhs = MW.w8_convex_bound(rng.normal(size=q), rng.normal(size=(A, q)), rng.dirichlet(np.ones(A)),
                                          rng.uniform(0.1, 2, q))
            self.assertLessEqual(lhs, rhs + 1e-12)

    def test_break_even_formula(self):
        be = RA.break_even(1.0, 1.01, 1.2, 1.05)
        self.assertAlmostEqual(be["p_star"], 0.01 / (0.01 + 0.15), places=12)
        p = be["p_star"]
        self.assertAlmostEqual((1 - p) * 1.0 + p * 1.2, (1 - p) * 1.01 + p * 1.05, places=12)
        self.assertEqual(RA.break_even(1.0, 0.9, 1.2, 1.1)["status"], "b_weakly_dominates")
        self.assertIsNone(RA.break_even(1.0, 1.1, 1.0, 1.2)["p_star"])


class TestE30CRegretFromReceipt(unittest.TestCase):
    """The referee's numbers, recomputed from the hash-pinned receipt."""
    @classmethod
    def setUpClass(cls):
        cls.out = RA.analyse(RA.load())

    def test_max_regret_ranking(self):
        want = {"FIXED_SHRINK": 0.020247133901925896, "POP": 0.03375127915044307, "GATE_SHRINK": 0.1313621862192209,
                "PERSONAL": 0.1677875882577602, "TRIM1": 0.17574045819741957, "GATE_TRIM": 0.1819216817867959,
                "MEDIAN": 0.288307750715038}
        self.assertEqual(self.out["max_regret_ranking"], list(want))
        for k, v in want.items():
            self.assertAlmostEqual(self.out["table"][k]["max_regret"], v, places=12)

    def test_break_even_values(self):
        want = {"PERSONAL_vs_GATE_TRIM_SPIKE": 0.13064844, "PERSONAL_vs_TRIM1_SPIKE": 0.17002396,
                "GATE_TRIM_vs_TRIM1_SPIKE": 0.23189970, "PERSONAL_vs_FIXED_SHRINK_SPIKE": 0.25852435,
                "PERSONAL_vs_FIXED_SHRINK_SHIFT": 0.03553028, "PERSONAL_vs_FIXED_SHRINK_SCALE3": 0.02729624}
        for k, v in want.items():
            self.assertAlmostEqual(self.out["break_even"][k]["p_star"], v, places=7, msg=k)

    def test_recovery_definitions(self):
        r = self.out["recovery_under_spike"]
        self.assertAlmostEqual(r["GATE_TRIM"]["recovery_of_degradation"], 0.542, places=3)
        self.assertAlmostEqual(r["GATE_TRIM"]["recovery_of_spike_loss"], 0.4715, places=4)
        self.assertAlmostEqual(r["TRIM1"]["recovery_of_degradation"], 0.8875, places=4)
        self.assertAlmostEqual(r["TRIM1"]["recovery_of_spike_loss"], 0.7366, places=4)

    def test_headline_and_mixture_bound(self):
        h, m = self.out["headline"], self.out["aggregate_mixture_upper_bound"]
        self.assertAlmostEqual(h["fixed_shrink_max_regret_reduction_vs_gate_trim"], 0.889, places=3)
        self.assertAlmostEqual(h["fixed_shrink_worst_mae_reduction_vs_personal"], 0.1251, places=4)
        self.assertAlmostEqual(h["fixed_shrink_clean_penalty_vs_personal"], 0.004211, places=6)
        self.assertLess(h["pop_worst_mae"], h["fixed_shrink_worst_mae"])
        self.assertAlmostEqual(m["unconstrained"]["max_regret_upper_bound"], 0.0137257, places=6)
        self.assertAlmostEqual(m["unconstrained"]["weights"]["FIXED_SHRINK"], 0.6779095, places=6)
        self.assertAlmostEqual(m["fixed_shrink_weight_needed_for_clean_cap_with_pop"], 0.9733, places=4)


if __name__ == "__main__":
    unittest.main()
