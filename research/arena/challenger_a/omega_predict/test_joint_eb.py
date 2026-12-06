"""Unit tests of the OMEGA-P1 estimator (software checks on simulated values; not evidence about HABS)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_eb as jeb  # noqa: E402


def _sim(n_sess=400, n_clip=6, rho=0.8, sb=1.0, sw=1.0, seed=0):
    rng = np.random.default_rng(seed)
    cov_b = sb * np.array([[1, rho], [rho, 1]])
    out = []
    for _ in range(n_sess):
        th = rng.multivariate_normal(np.zeros(2), cov_b)
        S = th + rng.normal(0, np.sqrt(sw), (n_clip, 2))
        Q = th + rng.normal(0, np.sqrt(sw), (n_clip, 2))
        out.append({"S": S, "Q": Q, "prior": np.zeros(2), "theta": th})
    return out


class JointEB(unittest.TestCase):
    def test_diagonal_posterior_is_normal_eb(self):
        est = {"Sb_inv": np.diag([1 / 2.0, 1 / 0.5]), "Sw": np.diag([1.0, 4.0])}
        S = np.array([[1.0, 2.0], [3.0, np.nan], [2.0, 0.0]])
        mu = np.array([0.5, -1.0])
        th = jeb.posterior(S, mu, est)
        # coordinate 0: n=3, prior var 2, noise 1 -> mu + sum(r-mu)/(n + sw/sb)
        self.assertAlmostEqual(th[0], 0.5 + (6.0 - 1.5) / (3 + 1 / 2.0))
        self.assertAlmostEqual(th[1], -1.0 + (3.0 + 1.0) / (2 + 4 / 0.5))

    def test_no_support_returns_prior(self):
        est = jeb.estimate(_sim(50))
        mu = np.array([0.3, -0.2])
        np.testing.assert_allclose(jeb.posterior(np.full((2, 2), np.nan), mu, est), mu)

    def test_estimate_recovers_offset_correlation(self):
        est = jeb.estimate(_sim(rho=0.8))
        sb = est["Sb"]
        r = sb[0, 1] / np.sqrt(sb[0, 0] * sb[1, 1])
        self.assertGreater(r, 0.6)
        self.assertLess(est["lambda_b"], 0.2)

    def test_cross_modal_borrowing_when_one_coordinate_missing(self):
        est = jeb.estimate(_sim(rho=0.8))
        S = np.column_stack([np.full(5, 2.0), np.full(5, np.nan)])
        th = jeb.posterior(S, np.zeros(2), est)
        self.assertGreater(th[1], 0.5)   # coordinate 1 is unobserved but correlated with coordinate 0
        est_d = jeb.estimate(_sim(rho=0.8), diagonal=True)
        self.assertAlmostEqual(jeb.posterior(S, np.zeros(2), est_d)[1], 0.0, places=6)

    def test_permuted_blocks_destroy_cross_covariance(self):
        est = jeb.estimate(_sim(rho=0.8), perm_blocks=[[0], [1]], rng=np.random.default_rng(1))
        sb = est["Sb"]
        self.assertLess(abs(sb[0, 1] / np.sqrt(sb[0, 0] * sb[1, 1])), 0.2)

    def test_theory_ratio_below_one_only_with_correlation(self):
        self.assertLess(jeb.theory_mse_ratio(jeb.estimate(_sim(rho=0.8, sw=4.0)), 5), 0.99)
        self.assertGreater(jeb.theory_mse_ratio(jeb.estimate(_sim(rho=0.0, sw=4.0)), 5), 0.97)


if __name__ == "__main__":
    unittest.main()
