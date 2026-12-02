"""ATLAS II: tests of the cross-panel information estimator and the robust design objective (synthetic)."""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from physiotrust.design import catalog_design as CD, panels as P


class CrossPanel(unittest.TestCase):
    def test_cross_panel_estimator_is_unbiased_and_in_panel_is_not(self):
        rng = np.random.default_rng(0)
        themes = np.repeat(np.arange(30), 3)
        mu = rng.normal(size=90) + np.repeat(rng.normal(size=30) * 2, 3)
        sel = list(range(0, 60))
        truth = P.i_cross(mu, mu, themes, sel)
        cross, inpanel = [], []
        for _ in range(20000):
            a, b, c = (mu + rng.normal(0, 0.5, 90) for _ in range(3))
            cross.append(P.i_cross(b, c, themes, sel))
            inpanel.append(P.i_cross(a, a, themes, sel))
        se = np.std(cross) / np.sqrt(len(cross))
        self.assertLess(abs(np.mean(cross) - truth), 4 * se)  # unbiased
        self.assertGreater(np.mean(inpanel) - truth, 10 * se)  # positive squared-noise bias

    def test_negative_values_are_kept(self):
        themes = np.array([0, 0])
        self.assertLess(P.i_cross(np.array([0.0, 1.0]), np.array([1.0, 0.0]), themes, [0, 1]), 0)


class FinitePopulation(unittest.TestCase):
    def test_complementary_panels_bias_matches_exact_enumeration(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(6, 3)) + rng.normal(size=(1, 3)) * 2
        Pm = np.eye(3) - 1 / 3
        mu, S = X.mean(0), np.cov(X, rowvar=False, ddof=1)
        vals = [X[list(B)].mean(0) @ Pm @ X[[i for i in range(6) if i not in B]].mean(0)
                for k in (1, 2, 3, 4, 5) for B in itertools.combinations(range(6), k)]
        by_k = {}
        for k in (1, 2, 3, 4, 5):
            by_k[k] = np.mean([X[list(B)].mean(0) @ Pm @ X[[i for i in range(6) if i not in B]].mean(0)
                               for B in itertools.combinations(range(6), k)])
            self.assertAlmostEqual(by_k[k], mu @ Pm @ mu - np.trace(Pm @ S) / 6, places=12)
        self.assertLess(by_k[3], mu @ Pm @ mu)  # complementary panels under-estimate

    def test_bias_bound_is_diagonal_term(self):
        s2, n, th = np.array([4.0, 4.0, 1.0]), np.array([40, 40, 10]), np.array([0, 0, 1])
        self.assertAlmostEqual(P.bias_bound(s2, n, th, [0, 1, 2]), 0.5 * 0.1 + 0.5 * 0.1)  # singleton theme adds 0

    def test_invalid_inputs_fail_explicitly(self):
        th = np.array([0, 0, 0, 1, 1, 1, 2])
        v = np.arange(7.0)
        with self.assertRaises(ValueError):
            P.validate_inputs(v, th, list("abcdefg"), 3)        # odd budget
        with self.assertRaises(ValueError):
            P.validate_inputs(v, th, list("abcdefg"), 8)        # exceeds eligible clips
        with self.assertRaises(ValueError):
            P.validate_inputs(v, th, list("abcdefa"), 4)        # duplicate keys
        with self.assertRaises(ValueError):
            P.validate_inputs(np.r_[v[:6], np.nan], th, list("abcdefg"), 4)
        self.assertEqual(P.top_pairs(lambda pr: 1.0, th, 4).__len__(), 4)  # singleton theme skipped


class Robust(unittest.TestCase):
    def test_robust_value_matches_min_centered_ss_over_boxes(self):
        mean, se = np.array([0.0, 1.0, 3.0]), np.array([0.2, 0.6, 0.5])
        grid = [np.linspace(m - s, m + s, 41) for m, s in zip(mean, se)]
        brute = min(CD._ss(np.array(t)) for t in itertools.product(*grid))
        self.assertAlmostEqual(P.robust_value(mean, se, [0, 1, 2]), brute, places=3)
        self.assertEqual(P.robust_value(mean, se, [1]), 0.0)
        self.assertAlmostEqual(P.robust_value(np.array([0.0, 0.1]), np.array([0.5, 0.5]), [0, 1]), 0.0)  # overlap

    def test_robust_exact_equals_brute_force(self):
        rng = np.random.default_rng(3)
        themes = np.repeat(np.arange(4), 3)
        mean, se = rng.normal(size=12), rng.uniform(0.05, 0.4, 12)
        for n in (2, 4, 6):
            best = max(sum(P.robust_value(mean, se, [i for i in sub if themes[i] == t]) for t in range(4))
                       for sub in itertools.combinations(range(12), n))
            sel = P.robust_exact(mean, se, themes, n)
            got = sum(P.robust_value(mean, se, [i for i in sel if themes[i] == t]) for t in range(4))
            self.assertEqual(len(sel), n)
            self.assertAlmostEqual(got, best, places=10)


if __name__ == "__main__":
    unittest.main()
