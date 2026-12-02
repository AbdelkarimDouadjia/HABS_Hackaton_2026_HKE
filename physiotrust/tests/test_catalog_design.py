"""ATLAS: independent tests of the exact catalog-design solver, baselines, certificates and partial identification."""
from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from physiotrust.design import catalog_design as CD


def _brute(cat, budget, exact=True):
    best = -1.0
    for k in range(budget + 1):
        for sub in itertools.combinations(range(len(cat.values)), k):
            c = int(cat.costs[list(sub)].sum())
            if (c == budget if exact else c <= budget):
                best = max(best, CD.information(cat, sub))
    return best


def _cat(seed, themes=5, size=3, costs=None):
    rng = np.random.default_rng(seed)
    return CD.Catalog.make(rng.normal(size=themes * size), np.repeat(np.arange(themes), size), costs)


class ExactSolver(unittest.TestCase):
    def test_dp_equals_brute_force_cardinality(self):
        for seed in range(6):
            cat = _cat(seed)
            for n in (2, 4, 6, 9):
                self.assertAlmostEqual(CD.solve_exact(cat, n, exact=True)["information"], _brute(cat, n), places=12)

    def test_dp_equals_brute_force_with_unequal_costs_and_sizes(self):
        rng = np.random.default_rng(7)
        cat = CD.Catalog.make(rng.normal(size=10), [0, 0, 0, 1, 1, 2, 2, 2, 2, 3], rng.integers(1, 4, 10))
        for b in (3, 5, 8, 11):
            self.assertAlmostEqual(CD.solve_exact(cat, b)["information"], _brute(cat, b, exact=False), places=12)

    def test_costly_extremes_infeasible_cheaper_interior_chosen(self):
        # one theme: extremes cost 5 each, interior clips cost 1; budget 4 allows only interior clips
        cat = CD.Catalog.make([-3.0, -0.5, 0.0, 0.6, 3.0], [0] * 5, [5, 1, 1, 1, 5])
        r = CD.solve_exact(cat, 4)
        self.assertEqual(r["selection"], [1, 2, 3])
        self.assertAlmostEqual(r["information"], _brute(cat, 4, exact=False))
        # a prefix-plus-suffix (extremes-first) rule would pick the infeasible extreme pair
        self.assertGreater(CD.information(cat, [0, 4]), r["information"])

    def test_edge_cases_are_guarded(self):
        cat = _cat(1)
        self.assertEqual(CD.frontier(cat, [0, 1]), {0: 0.0, 1: 0.0})
        costly = CD.Catalog.make([0.0, 1.0, 2.0], [0, 0, 0], [1, 2, 3])
        with self.assertRaises(ValueError):
            CD.frontier(costly, [3])
        r = CD.minimum_budget(cat, 100.0, 1.0, nmax=4)
        self.assertEqual(r["status"], "impossible_within_declared_maximum")
        with self.assertRaises(ValueError):
            CD.minimum_budget(cat, 1.0, 1.0, nmax=999)

    def test_frontier_matches_single_solves_and_is_nondecreasing(self):
        cat = _cat(3, themes=8)
        fr = CD.frontier(cat, range(0, 25))
        for n in (0, 1, 2, 7, 13, 24):
            self.assertAlmostEqual(fr[n], CD.solve_exact(cat, n, exact=True)["information"], places=12)
        self.assertTrue(all(fr[n + 1] >= fr[n] - 1e-12 for n in range(24)))


class Baselines(unittest.TestCase):
    def test_uniform_expectation_formula_and_monte_carlo(self):
        cat = _cat(11, themes=12)
        i_all = CD.information(cat, range(len(cat.values)))
        M = len(cat.values)
        for n in (0, 1, 5, 17, M):
            closed = i_all / 2 * (3 * n / M - 1 + math.comb(M - 3, n) / math.comb(M, n)) if n <= M - 3 else i_all / 2 * (3 * n / M - 1)
            self.assertAlmostEqual(CD.uniform_expectation(cat, n), closed, places=12)
        rng = np.random.default_rng(1)
        mc = np.mean([CD.information(cat, rng.choice(M, 17, replace=False)) for _ in range(20000)])
        self.assertAlmostEqual(mc / CD.uniform_expectation(cat, 17), 1.0, delta=0.02)
        self.assertEqual(CD.uniform_expectation(cat, 0), 0.0)
        self.assertAlmostEqual(CD.uniform_expectation(cat, M), i_all, places=12)
        with self.assertRaises(ValueError):
            CD.uniform_expectation(cat, M + 1)

    def test_uniform_expectation_unequal_theme_sizes(self):
        rng = np.random.default_rng(2)
        cat = CD.Catalog.make(rng.normal(size=9), [0, 0, 1, 1, 1, 1, 2, 3, 3])
        mc = np.mean([CD.information(cat, rng.choice(9, 5, replace=False)) for _ in range(40000)])
        self.assertAlmostEqual(mc / CD.uniform_expectation(cat, 5), 1.0, delta=0.02)

    def test_paired_theme_expectations_monte_carlo(self):
        cat = _cat(5, themes=10)
        pe = CD.paired_theme_expectations(cat, 4)
        rng = np.random.default_rng(3)
        G = cat.theme_groups()
        sims = []
        for _ in range(20000):
            sel = []
            for t in rng.choice(len(G), 4, replace=False):
                sel += list(rng.choice(G[t], 2, replace=False))
            sims.append(CD.information(cat, sel))
        self.assertAlmostEqual(np.mean(sims) / pe["random_pair"], 1.0, delta=0.02)
        self.assertGreaterEqual(pe["max_contrast_pair"], pe["random_pair"])


class Certificates(unittest.TestCase):
    def test_two_visit_interval_is_valid(self):
        cat = _cat(9, themes=14)
        r = CD.two_visit_interval(cat, 6, np.random.default_rng(0), restarts=200)
        self.assertEqual(r["status"], "optimality_interval")
        self.assertLessEqual(r["lower_bound_feasible"], r["upper_bound"] + 1e-12)
        v1, v2 = r["selection"]["visit1"], r["selection"]["visit2"]
        self.assertFalse(set(cat.themes[v1]) & set(cat.themes[v2]))
        self.assertAlmostEqual(r["lower_bound_feasible"], min(CD.information(cat, v1), CD.information(cat, v2)))
        self.assertAlmostEqual(r["upper_bound"], CD.solve_exact(cat, 12, exact=True)["information"] / 2)

    def test_inverse_problem_statuses_and_certificate(self):
        cat = _cat(4, themes=10)
        fr = CD.frontier(cat, range(31))
        r = CD.minimum_budget(cat, 1.2, 1.0)
        self.assertEqual(r["status"], "feasible")
        n = r["minimum_clips"]
        self.assertGreaterEqual(fr[n], 1.44 - 1e-12)
        self.assertLess(fr[n - 1], 1.44)
        self.assertEqual(CD.minimum_budget(cat, 100.0, 1.0)["status"], "impossible_with_entire_inventory")
        self.assertEqual(CD.minimum_budget(cat, None, 1.0)["status"], "insufficient_information_noise_scale_unknown")


class PartialIdentification(unittest.TestCase):
    def test_common_intersection_gives_zero(self):
        r = CD.minimum_heterogeneity([0, 0.5, 0.2], [1, 2, 0.8])
        self.assertTrue(r["common_intersection"])
        self.assertAlmostEqual(r["v_min"], 0.0)

    def test_disjoint_intervals_positive_and_matches_brute_force(self):
        lo, hi, w = np.array([0.0, 2.0, 5.0]), np.array([1.0, 3.0, 6.0]), np.array([1.0, 2.0, 1.0])
        r = CD.minimum_heterogeneity(lo, hi, w)
        grid = np.linspace(-1, 7, 80001)
        d = lambda mu: np.where(mu < lo, lo - mu, np.where(mu > hi, mu - hi, 0.0))
        brute = min(float(((w / w.sum()) * d(m) ** 2).sum()) for m in grid)
        self.assertFalse(r["common_intersection"])
        self.assertGreater(r["v_min"], 0)
        self.assertAlmostEqual(r["v_min"], brute, places=6)
        # equals the weighted variance of the nearest-point projection at the optimal centre
        th = np.clip(r["mu"], lo, hi)
        wn = w / w.sum()
        self.assertAlmostEqual(r["v_min"], float((wn * (th - (wn * th).sum()) ** 2).sum()), places=9)

    def test_invalid_intervals_refused(self):
        with self.assertRaises(ValueError):
            CD.minimum_heterogeneity([1.0], [0.0])


if __name__ == "__main__":
    unittest.main()
