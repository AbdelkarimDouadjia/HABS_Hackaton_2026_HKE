"""Reference-stability envelope: exhaustive subset checks, equivalence with the frozen estimators, edge cases."""
from __future__ import annotations

import unittest
from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd

from physiotrust import reference_stability as RS
from physiotrust.method import calibration as cal
from physiotrust.method import robust_rest_eb as rr


class Equivalence(unittest.TestCase):
    def test_matches_frozen_correction(self):
        rng = np.random.default_rng(0)
        k = len(cal.OUTCOMES)
        for missing in (False, True):
            X = rng.normal(size=(7, k))
            X[rng.random(X.shape) < 0.2] = np.nan
            rows = pd.DataFrame({"support_eligible": True}, index=range(7))
            for c in cal.COORDINATE_QUALITY:
                rows[c] = 1.0
            res = pd.DataFrame(X, index=range(7))
            b, _, _ = cal.correction(rows, res, missing)
            env = RS.coordinate_envelopes(X, 0, strict=not missing)
            for j in range(k):
                self.assertAlmostEqual(env[j].estimate, b[j], places=14)

    def test_matches_operational_eb_rules(self):
        rng = np.random.default_rng(1)
        for kind in ("normal", "huber", "laplace", "zero"):
            for _ in range(30):
                r, pr, lam = rng.normal(size=rng.integers(1, 9)), rng.normal(), float(rng.uniform(0.1, 10))
                self.assertAlmostEqual(RS.estimate(r, prior=pr, lam=lam, kind=kind),
                                       rr._eval_eb_1d(r, pr, kind, lam), places=12)


class Exhaustive(unittest.TestCase):
    def test_envelope_equals_brute_force(self):
        rng = np.random.default_rng(2)
        checked = 0
        for kind in ("normal", "laplace", "huber", "zero"):
            for _ in range(60):
                n = int(rng.integers(0, 9))
                r = rng.standard_t(2, size=n) * rng.choice([0.1, 1, 10])
                pr, lam = float(rng.normal()), float(rng.choice([0.0, 0.5, 5.0, 20.0]))
                if kind == "huber" and lam == 0.0:
                    lam = 0.5
                ms = int(rng.choice([0, 0, 2, 4]))
                for b in range(0, n + 2):
                    e = RS.envelope(r, b, prior=pr, lam=lam, kind=kind, min_support=ms)
                    lo, hi = RS.exhaustive_envelope(r, b, prior=pr, lam=lam, kind=kind, min_support=ms)
                    tol = 1e-8 if kind == "huber" else 1e-12
                    self.assertAlmostEqual(e.lower, lo, delta=tol * max(1, abs(lo)))
                    self.assertAlmostEqual(e.upper, hi, delta=tol * max(1, abs(hi)))
                    self.assertLessEqual(e.lower, e.estimate + 1e-12)
                    self.assertGreaterEqual(e.upper, e.estimate - 1e-12)
                    checked += 1
        self.assertGreater(checked, 1000)

    def test_exact_rational_normal(self):
        """Integer data: the closed form equals exact rational arithmetic over every subset."""
        r = [-7, -3, 0, 2, 2, 9, 15]
        for b in range(len(r) + 1):
            vals = [Fraction(sum(r[i] for i in keep), len(keep) + 5)
                    for d in range(b + 1) for keep in combinations(range(len(r)), len(r) - d)]
            e = RS.envelope(np.array(r, float), b)
            self.assertEqual(Fraction(e.lower).limit_denominator(10**6), min(vals))
            self.assertEqual(Fraction(e.upper).limit_denominator(10**6), max(vals))

    def test_budget_monotone(self):
        r = np.array([-2.0, -0.5, 0.1, 0.4, 3.0, 8.0])
        widths = [RS.envelope(r, b).width for b in range(7)]
        self.assertTrue(all(a <= b + 1e-15 for a, b in zip(widths, widths[1:])))


class EdgeCases(unittest.TestCase):
    def test_zero_support(self):
        for arr in (np.array([]), np.array([np.nan, np.inf])):
            e = RS.envelope(arr, 3, prior=0.7)
            self.assertEqual((e.n, e.lower, e.upper, e.estimate), (0, 0.7, 0.7, 0.7))

    def test_budget_zero_is_point(self):
        e = RS.envelope(np.array([1.0, 2.0, 3.0]), 0)
        self.assertEqual(e.lower, e.upper)
        self.assertAlmostEqual(e.estimate, 6 / 8)

    def test_budget_larger_than_support_reaches_prior(self):
        e = RS.envelope(np.array([4.0, 5.0]), 10, prior=0.0)
        self.assertEqual(e.lower, 0.0)          # delete everything -> prior
        self.assertAlmostEqual(e.upper, 9 / 7)  # no deletion: every deletion also shrinks toward the prior

    def test_invalid_budget(self):
        for b in (-1, 1.5):
            with self.assertRaises(ValueError):
                RS.envelope(np.array([1.0]), b)

    def test_negative_residuals(self):
        e = RS.envelope(np.array([-5.0, -4.0, -3.0]), 1)
        self.assertAlmostEqual(e.lower, -12 / 8)
        self.assertAlmostEqual(e.upper, -7 / 7)

    def test_min_support_fallback(self):
        e = RS.envelope(np.array([1.0, 1.0, 1.0]), 1, min_support=3, prior=0.0)
        self.assertEqual(e.lower, 0.0)           # one deletion leaves 2 < 3 values -> prior
        self.assertAlmostEqual(e.upper, 3 / 8)

    def test_large_offset_stability(self):
        base = 1e12
        r = base + np.array([0.0, 1.0, 2.0, 3.0])
        e = RS.envelope(r, 1, prior=base, lam=5.0)
        self.assertAlmostEqual(e.lower - base, 3 / 8, places=6)
        self.assertAlmostEqual(e.upper - base, 6 / 8, places=6)

    def test_coherent_shift_width_change_is_bounded_not_zero(self):
        """Corrected 6 Dec 2026 (was test_coherent_shift_is_invisible, tolerance 0.5): with a fixed prior a coherent
        shift delta moves the normal-rule width by at most |delta| * (c(n) - c(n - b)), c(m) = m / (m + lam); the
        estimate moves by much more. Low sensitivity, not invisibility (dominion/MATHEMATICS.md)."""
        r = np.array([-0.3, 0.1, 0.2, 0.5])
        a, b = RS.envelope(r, 1), RS.envelope(r + 2.0, 1)
        c = lambda m: m / (m + 5.0)
        self.assertLessEqual(abs(b.width - a.width), 2.0 * (c(4) - c(3)) + 1e-12)
        self.assertGreater(b.estimate - a.estimate, 0.8)
        self.assertGreater(RS.envelope(np.ones(5), 1).width, RS.envelope(np.zeros(5), 1).width)  # 0 -> 1/18

    def test_duplicate_slots_outer_budget(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            groups = [rng.normal(size=1).repeat(int(rng.integers(1, 4))) for _ in range(int(rng.integers(1, 5)))]
            mult = np.array([len(g) for g in groups])
            for pb in range(len(groups) + 1):
                vb = RS.value_budget(mult, pb)
                e = RS.envelope(np.concatenate(groups), vb)
                for d in range(pb + 1):
                    for keep in combinations(range(len(groups)), len(groups) - d):
                        vals = np.concatenate([groups[i] for i in keep]) if keep else np.array([])
                        t = RS.estimate(vals)
                        self.assertGreaterEqual(t, e.lower - 1e-12)
                        self.assertLessEqual(t, e.upper + 1e-12)

    def test_strict_rows_outer_bound(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(6, 3))
        X[1, 2] = np.nan
        env = RS.coordinate_envelopes(X, 2, strict=True)
        C = X[np.isfinite(X).all(axis=1)]
        for d in range(3):
            for keep in combinations(range(len(C)), len(C) - d):
                for j in range(3):
                    t = RS.estimate(C[list(keep), j])
                    self.assertGreaterEqual(t, env[j].lower - 1e-12)
                    self.assertLessEqual(t, env[j].upper + 1e-12)

    def test_midpoint_minimises_worst_distance(self):
        e = RS.envelope(np.array([-1.0, 0.0, 4.0]), 1)
        self.assertAlmostEqual(max(abs(e.midpoint - e.lower), abs(e.midpoint - e.upper)), e.width / 2)


if __name__ == "__main__":
    unittest.main()
