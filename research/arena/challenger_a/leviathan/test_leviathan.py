"""Tests for the LEVIATHAN mathematics, missingness contracts and optimiser certificate (synthetic only).

    python -B -m unittest research/arena/challenger_a/leviathan/test_leviathan.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bounded as BP  # noqa: E402


class ExcessLoss(unittest.TestCase):
    def test_bound_holds_for_random_outcomes(self):
        rng = np.random.default_rng(1)
        for _ in range(5000):
            J = int(rng.integers(1, 9))
            a, y0, d, y = rng.random(J), rng.normal(size=J), rng.normal(size=J) * 2, rng.normal(size=J) * 3
            self.assertLessEqual(BP.loss(y, y0 + d, a) - BP.loss(y, y0, a), BP.excess_bound(d, a) + 1e-12)

    def test_bound_is_attained_both_ways(self):
        a, y0, d = np.array([.2, .5, .3]), np.array([1., 0., -1.]), np.array([.3, -.4, 0.])
        self.assertAlmostEqual(BP.loss(y0, y0 + d, a) - BP.loss(y0, y0, a), BP.excess_bound(d, a))
        self.assertAlmostEqual(BP.loss(y0 + d, y0 + d, a) - BP.loss(y0 + d, y0, a), -BP.excess_bound(d, a))

    def test_impossibility_minimal_witness(self):
        self.assertEqual((BP.loss([0.], [0.]), BP.loss([0.], [1.])), (0.0, 1.0))
        for y in np.linspace(-3, 3, 601):
            self.assertEqual(BP.scalar_improves(y, 0.0, 1.0), abs(y - 1.0) < abs(y))

    def test_expected_gain_integral_and_overshoot(self):
        s = np.random.default_rng(2).gamma(2.0, 1.0, 100001)
        med = float(np.median(s))
        self.assertAlmostEqual(BP.expected_gain(s, 0.0, 0.8 * med), BP.expected_gain_integral(s, 0.0, 0.8 * med),
                               places=4)
        self.assertGreater(BP.expected_gain(s, 0.0, 0.8 * med), 0)
        self.assertLess(BP.expected_gain(s, 0.0, 3.0 * med), 0)

    def test_support_sensitivity_tight(self):
        r, y0 = np.array([.3, .1]), np.zeros(2)
        self.assertAlmostEqual(BP.loss(y0 + r, y0 - r) - BP.loss(y0 + r, y0 + r), 2 * r.sum())
        rng = np.random.default_rng(3)
        for _ in range(2000):
            d, dp = BP.clip_correction(rng.normal(size=2) * 3, r), BP.clip_correction(rng.normal(size=2) * 3, r)
            y = rng.normal(size=2) * 2
            self.assertLessEqual(abs(BP.loss(y, y0 + d) - BP.loss(y, y0 + dp)), 2 * r.sum() + 1e-12)

    def test_corrupted_anchor_escapes_the_budget(self):
        self.assertAlmostEqual(BP.loss([0.], [1.1]) - BP.loss([0.], [0.]), 1.1)   # anchor error 1, budget 0.1


class Projections(unittest.TestCase):
    def test_weighted_l1_projection_feasible_and_idempotent(self):
        rng = np.random.default_rng(4)
        for _ in range(300):
            J = int(rng.integers(1, 8))
            d, a, B = rng.normal(size=J) * 3, rng.random(J) + .05, float(rng.random() * 2)
            x = BP.project_weighted_l1(d, a, B)
            self.assertLessEqual(BP.excess_bound(x, a), B + 1e-9)
            np.testing.assert_allclose(BP.project_weighted_l1(x, a, B), x, atol=1e-9)
            self.assertTrue(np.all(np.sign(x) * np.sign(d) >= 0))

    def test_clip_rejects_negative_radius(self):
        with self.assertRaises(ValueError):
            BP.clip_correction([1.0], [-0.1])


class Missingness(unittest.TestCase):
    MOD = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3])          # HABS layout: EEG(4) ECG(2) EDA(2) RESP(2)

    def test_retrospective_weights_are_convex(self):
        rng = np.random.default_rng(5)
        for _ in range(500):
            m = rng.random(10) < .5
            if m.any():
                w = BP.retrospective_weights(m, self.MOD)
                self.assertAlmostEqual(w.sum(), 1.0)
                self.assertTrue(np.all(w[~m] == 0) and np.all(w >= 0))

    def test_full_mask_budget_does_not_transfer(self):
        d = np.zeros(10)
        d[6] = 1.0
        full = BP.excess_bound(d, BP.retrospective_weights(np.ones(10, bool), self.MOD))
        worst, mask = BP.worst_mask_excess(d, self.MOD)
        self.assertAlmostEqual(full, 1 / 8)
        self.assertAlmostEqual(worst, 1.0)
        self.assertEqual(np.flatnonzero(mask).tolist(), [6])

    def test_uniform_radius_covers_every_mask(self):
        rng = np.random.default_rng(6)
        for _ in range(20):
            d = BP.clip_correction(rng.normal(size=10) * 2, np.full(10, .25))
            worst, _ = BP.worst_mask_excess(d, self.MOD)
            self.assertLessEqual(worst, .25 + 1e-12)
            self.assertAlmostEqual(worst, np.max(np.abs(d)))


class RegretAlgebra(unittest.TestCase):
    def test_difference_bounds(self):
        rng = np.random.default_rng(7)
        for _ in range(3000):
            R = {k: {e: float(rng.random()) for e in "ABCD"} for k in ("P", "Q", "S", "M")}
            mr = BP.max_regret(R, ["S", "M"], ["P", "Q"])
            lo, hi = BP.mr_difference_bounds(R, "S", "M")
            self.assertLessEqual(lo - 1e-12, mr["S"] - mr["M"])
            self.assertLessEqual(mr["S"] - mr["M"], hi + 1e-12)

    def test_direction_witness(self):
        w = BP.witnesses()["T8"]
        self.assertEqual((w["pooled_A"], w["pooled_B"]), (1.0, 1.0))
        self.assertGreater(w["worst_A"], w["worst_B"])


class OptimiserCertificate(unittest.TestCase):
    def test_cutting_plane_matches_exact_lp_and_bounds_grid(self):
        import opt_certificate as OC
        ts = OC.toy_training(seed=7, sessions=4)
        fw = OC.A.fit_fold_weights(ts)
        for arm, free in (("SHRINK_T", (0, 1)), ("MIX_T", (0, 1, 2))):
            P = OC.Problem(ts, free=free, cap=fw["training_clean_cap"])
            c = OC.certificate(P, np.asarray(fw[arm], float))
            self.assertAlmostEqual(c["lower_bound"], OC.exact_lp(P), places=9)
            self.assertGreaterEqual(c["gap_incumbent"], -1e-9)
            self.assertTrue(c["incumbent_feasible"])


if __name__ == "__main__":
    unittest.main()
