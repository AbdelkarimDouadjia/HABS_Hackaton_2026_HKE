"""Tests for voi.py: the bounds, martingale coherence, the closed form, the V = 0 condition, value versus confidence,
the quality gate, the stopping bound, and agreement with the decision_math action convention."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "ascent" / "math"))

import voi as V  # noqa: E402

P_GRID = (0.03, 0.2, 0.36, 0.5, 0.64, 0.8, 0.97)
C_GRID = (0.1, 0.35, 0.5)
S_GRID = (0.25, 1.0, 2.5)


class Bounds(unittest.TestCase):
    def test_zero_le_value_le_risk(self):
        for p in P_GRID:
            for c in C_GRID:
                for s in S_GRID:
                    g = V.gaussian_expected_posterior_risk(p, s, c)
                    v = V.risk(p, c) - g["expected_risk"]
                    self.assertGreaterEqual(v, -1e-9, (p, c, s))
                    self.assertLessEqual(v, V.risk(p, c) + 1e-9, (p, c, s))

    def test_martingale_coherence(self):
        for p in P_GRID:
            for s in S_GRID:
                g = V.gaussian_expected_posterior_risk(p, s, 0.35)
                self.assertAlmostEqual(g["mean_posterior"], p, places=7)
                self.assertAlmostEqual(sum(g["p_actions"].values()), 1.0, places=7)

    def test_closed_form_matches_quadrature(self):
        for p in P_GRID:
            for c in C_GRID:
                for s in S_GRID:
                    q = V.gaussian_expected_posterior_risk(p, s, c)["expected_risk"]
                    self.assertAlmostEqual(q, V.gaussian_expected_posterior_risk_closed(p, s, c), places=5)

    def test_closed_form_zero_one_loss(self):
        p, s = 0.7, 1.3
        l0 = V.logit(p)
        bayes_err = p * V.phi_cdf(-l0 / s - s / 2) + (1 - p) * V.phi_cdf(l0 / s - s / 2)
        self.assertAlmostEqual(V.gaussian_expected_posterior_risk_closed(p, s, 0.5), bayes_err, places=12)

    def test_value_approaches_perfect_information(self):
        for p in (0.2, 0.5, 0.8):
            r = V.risk(p, 0.35)
            v = r - V.gaussian_expected_posterior_risk_closed(p, 12.0, 0.35)
            self.assertGreater(v, 0.99 * r)
            self.assertAlmostEqual(V.binary_channel(p, 1.0, 0.35)["V"], r, places=12)  # Z = Y: EVPI = r(p)

    def test_value_monotone_in_separation(self):  # equal-variance Gaussian channels are Blackwell-ordered in s
        for p in P_GRID:
            vs = [V.risk(p, 0.35) - V.gaussian_expected_posterior_risk_closed(p, s, 0.35)
                  for s in np.linspace(0.05, 6, 40)]
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(vs, vs[1:])), p)

    def test_no_evidence_no_value(self):
        self.assertEqual(V.decide(0.6, 0.0, 0.35, 0.0)["V"], 0.0)


class ValueIsNotConfidence(unittest.TestCase):
    def test_bounded_evidence_cannot_cross_boundary_gives_exact_zero(self):
        # p = 0.95, c = 0.35: act A. A channel with acc 0.7 moves the posterior to 0.89 or 0.98, still A
        # (>= 0.65). V must be exactly 0, although r(p) = 0.05 > 0.
        out = V.binary_channel(0.95, 0.7, 0.35)
        self.assertEqual(out["actions_after"], ["predict_A", "predict_A"])
        self.assertAlmostEqual(out["V"], 0.0, places=15)
        self.assertGreater(V.risk(0.95, 0.35), 0)

    def test_higher_uncertainty_can_have_lower_value(self):
        # Ranking by uncertainty is not ranking by value (why the failed A1 guided acquisition is a different rule)
        v_uncertain = V.risk(0.5, 0.35) - V.gaussian_expected_posterior_risk_closed(0.5, 0.2, 0.35)
        v_confident = V.risk(0.8, 0.35) - V.gaussian_expected_posterior_risk_closed(0.8, 3.0, 0.35)
        self.assertGreater(V.risk(0.5, 0.35), V.risk(0.8, 0.35))
        self.assertLess(v_uncertain, v_confident)

    def test_confidence_only_evidence_never_reverses_choice(self):
        # A confidence-only change multiplies the logit by exp(a) > 0 (decision_math.eta_conf). It can switch between
        # act and abstain but never between A and B.
        import decision_math as DM
        rng = np.random.default_rng(0)
        eta = rng.normal(0, 2, 5000)
        eta[:50] = 0.0
        a = rng.normal(0, 1.5, 5000)
        new = DM.eta_conf(eta, a)
        pa, pn = 1 / (1 + np.exp(-eta)), 1 / (1 + np.exp(-new))
        for po, pn_ in zip(pa, pn):
            ao, an = V.action(po, 0.35), V.action(pn_, 0.35)
            self.assertFalse({ao, an} == {"predict_A", "predict_B"})


class PolicyAndGate(unittest.TestCase):
    def test_invalid_measurement_rejected(self):
        d = V.decide(0.5, 3.0, 0.35, 0.0, "invalid")
        self.assertEqual((d["V"], d["acquire"], d["reason"]), (0.0, False, "measurement_rejected_quality_gate"))

    def test_degraded_shrinks_value(self):
        a, b = V.decide(0.6, 2.0, 0.35, 0.0, "valid")["V"], V.decide(0.6, 2.0, 0.35, 0.0, "degraded")["V"]
        self.assertLess(b, a)
        self.assertAlmostEqual(b, V.decide(0.6, 2.0 * V.DEGRADED_FACTOR, 0.35, 0.0)["V"], places=15)

    def test_stopping_bound(self):
        d = V.decide(0.97, 5.0, 0.35, 0.05)  # r = 0.03 <= k = 0.05
        self.assertEqual((d["acquire"], d["reason"]), (False, "stopping_bound_risk_le_cost"))
        self.assertLessEqual(d["V"], 0.05)

    def test_acquire_iff_value_exceeds_cost(self):
        for p in P_GRID:
            for k in (0.0, 0.02, 0.1):
                d = V.decide(p, 1.5, 0.35, k)
                self.assertEqual(d["acquire"], d["V"] > k)

    def test_action_convention_matches_decision_math(self):
        import decision_math as DM
        for p in np.linspace(0.01, 0.99, 99):
            for c in (0.2, 0.35, 0.5):
                loss_act, act = DM.decision_loss(np.array([p]), np.array([1.0]), c)
                self.assertEqual(bool(act[0]), V.action(p, c) != "abstain")
                # Expected loss of decision_math's action at posterior p equals r(p).
                l1 = DM.decision_loss(np.array([p]), np.array([1.0]), c)[0][0]
                l0 = DM.decision_loss(np.array([p]), np.array([0.0]), c)[0][0]
                self.assertAlmostEqual(p * l1 + (1 - p) * l0, V.risk(p, c), places=12)

    def test_vectors_file_reproducible(self):
        path = HERE / "voi_test_vectors.json"
        stored = json.loads(path.read_text(encoding="utf-8"))["vectors"]
        fresh = V.test_vectors()
        self.assertEqual(len(stored), len(fresh))
        for a, b in zip(stored, fresh):
            self.assertAlmostEqual(a["V"], b["V"], places=12)
            self.assertEqual(a["acquire"], b["acquire"])


if __name__ == "__main__":
    unittest.main()
