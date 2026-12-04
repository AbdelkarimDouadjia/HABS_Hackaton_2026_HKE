"""VERDICT: adversarial and exactness tests."""
from __future__ import annotations

import itertools
import math
import unittest
from pathlib import Path

import numpy as np

from physiotrust.design import assignment_graph as AG, verdict as V

LABELS = Path("F:/HABS_Competition_Sprint_2026/local-output/paired-input-view/labels_train.csv")
PARTS = Path("F:/HABS_Competition_Sprint_2026/H100_NON_C1_DEPLOYMENT/qa/c2-local-input-view/participants_train.csv")


class WithdrawnInterval(unittest.TestCase):
    def test_realized_cross_product_interval_excludes_truth(self):
        Y = np.array([[1, 1], [1, 1], [9, 3], [9, 3]], float)
        P = np.eye(2) - 0.5
        mu = Y.mean(0)
        target = mu @ P @ mu
        cross = Y[:2].mean(0) @ P @ Y[2:].mean(0)
        S = np.cov(Y, rowvar=False, ddof=1)
        D = float(np.trace(P @ np.diag(np.diag(S)))) / len(Y)
        self.assertAlmostEqual(target, 4.5)
        self.assertAlmostEqual(cross, 0.0)
        self.assertAlmostEqual(D, 2.833333333333333)
        self.assertGreater(S[0, 1], 0)                      # positive co-rater covariance
        self.assertFalse(cross <= target <= cross + D)       # the withdrawn interval fails

    def test_conservative_difference_interval(self):
        L1, U1, L2, U2 = 1.0, 3.0, 2.0, 5.0
        self.assertEqual((L1 - U2, U1 - L2), (-4.0, 1.0))  # not (L1 - L2, U1 - U2)


class CommonAudience(unittest.TestCase):
    def test_sign_unidentifiable_when_coverage_le_N(self):
        N = 6
        for na, nb in itertools.product(range(1, 6), repeat=2):
            if na + nb > N:
                continue
            best = max(((ta + (N - na)) / N) - ((tb + 9 * (N - nb)) / N)
                       for ta in (na, 9 * na) for tb in (nb, 9 * nb))
            self.assertLessEqual(best, 1e-12)
        na, nb = 4, 4  # coverage above N can sign-identify
        self.assertGreater((9 * na + (N - na)) / N - (nb + 9 * (N - nb)) / N, 0)


class Certificate(unittest.TestCase):
    def test_hoeffding_radius_formula(self):
        blocks = [("p1", [0, 1], np.array([0.5, -0.5])), ("p2", [0, 1], np.array([0.25, -0.25])), ("p1", [2], np.array([0.0]))]
        r = V.hoeffding_radius(blocks, 0.05)
        self.assertAlmostEqual(r, math.sqrt(32 * math.log(20) * (1.0 ** 2 + 0.5 ** 2)))

    def test_irls_weights_stay_feasible(self):
        rng = np.random.default_rng(0)
        blocks = [(f"p{i}", sorted(rng.choice(3, 2, replace=False).tolist()), None) for i in range(30)]
        u = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
        wls, L = V._weights_ls([(p, c) for p, c, _ in blocks], None, u)
        wopt, resid = V._weights_irls(wls, u, None)
        self.assertLess(resid, 1e-8)
        self.assertLessEqual(V.hoeffding_radius(wopt, 0.05), V.hoeffding_radius(wls, 0.05) + 1e-9)


class Acquisition(unittest.TestCase):
    def test_closed_form_matches_loop(self):
        r0, s2, se = 0.16346153846153844, 2.120606291562835, 0.25
        n = V.pair_blocks_needed(r0, s2, se)["n"]
        L = np.diag([0.0, 0.0])
        k = 0
        r = r0
        while s2 * r > se ** 2:
            k += 1
            r = r0 / (1 + k * r0 / 2)
        self.assertEqual(n, k)
        self.assertEqual(n, 56)


class Checkpoint(unittest.TestCase):
    def test_exact_completion_beats_greedy_counterexample(self):
        # owner: A gain 0.6/rating at cost 2 (up to 2), B gain 0.8 at cost 3 (up to 1); need 0.7
        r = V.min_cost_completion([(0.6, 2, 2), (0.8, 3, 1)], 0.7)
        self.assertEqual(r["status"], "feasible")
        self.assertEqual(r["cost"], 3)  # greedy by gain-per-cost buys two A ratings (cost 4)
        self.assertEqual(r["counts"], [0, 1])

    def test_exact_fraction_rejects_shortfall_below_float_tolerance(self):
        # Strictly infeasible by 5e-13 must NEVER be accepted as feasible
        r = V.min_cost_completion([(0.9999999999995, 1, 1)], 1.0)
        self.assertEqual(r["status"], "infeasible")

    def test_bounded_residual_bias_allowance(self):
        h0 = np.array([0.5, -0.5, 0.0, 0.0])
        h = h0 + np.array([0.001, -0.002, 0.001, 0.0])
        b = V.bounded_residual_bias_bound(h, h0)
        self.assertAlmostEqual(b["max_residual_bias_allowance"], 4.0 * 0.004)

    def test_fixed_policy_scalar_pass_is_not_confidence(self):
        self.assertAlmostEqual(V.fixed_policy_pass_probability(9, 0.2), 0.8 ** 9)
        self.assertGreater(V.fixed_policy_pass_probability(9, 0.2), 0.13)
        self.assertGreater(V.binomial_upper_bound(0, 9), 0.1)   # zero errors in 9 does not certify risk < 0.1
        self.assertLess(V.binomial_upper_bound(0, 29), 0.1)    # 29 is the best-case nonvacuity size at 95%

    def test_unnormalized_direction_rescaling(self):
        u = np.array([0.25, -0.25] * 4)
        self.assertAlmostEqual(np.linalg.norm(u), 1 / math.sqrt(2))
        self.assertAlmostEqual(np.linalg.norm(u / np.linalg.norm(u)), 1.0)


@unittest.skipUnless(LABELS.is_file() and PARTS.is_file(), "pinned tables not available")
class Eligibility(unittest.TestCase):
    def test_set_equality_not_count(self):
        elig, ev = V.authoritative_allowlist(LABELS, PARTS)
        self.assertTrue(ev["pinned_hashes_verified"])
        self.assertEqual(ev["masked_excluded"], 29)
        f = V.load_ratings(LABELS, elig)
        chk = V.verify_selection(set(f.pid), elig)
        self.assertTrue(chk["sets_equal"])
        self.assertFalse(V.verify_selection(set(list(elig)[:-1]) | {"P99999"}, elig)["sets_equal"])  # equal counts, unequal sets


if __name__ == "__main__":
    unittest.main()
