"""E24C tests: exact ordinal invariance, information boundary, and adversarial Simulations A-E (software
validation only; synthetic outcomes carry no HABS evidential weight)."""
from __future__ import annotations

import unittest
import warnings

import numpy as np

from physiotrust import e24c_ordinal as O
from physiotrust import e24c_synth as SY

warnings.filterwarnings("ignore")
CTX = ["ctx_order", "ctx_day", "ctx_norm"]


def _ev(f, phys=None):
    return O.evaluate(f, phys, n_boot=200, n_ctrl=10)


class Invariance(unittest.TestCase):
    def test_targets_invariant_to_strictly_increasing_maps(self):
        f = SY.make(n_people=20, seed=21, scale_sd=0.5)
        g = f.copy()
        rng = np.random.default_rng(0)
        for p in g.pid.unique():
            m = g.pid == p
            a, b = rng.normal(), np.exp(rng.normal())
            g.loc[m, "r"] = np.exp(a + b * g.loc[m, "r"] / 3) + np.tanh(g.loc[m, "r"])  # strictly increasing
        P1, P2 = O.build(f)["pairs"], O.build(g)["pairs"]
        self.assertEqual(len(P1), len(P2))
        np.testing.assert_array_equal(np.sign(P1.dr.to_numpy()), np.sign(P2.dr.to_numpy()))

    def test_information_boundary_targets_and_future_never_enter_features(self):
        f = SY.make(n_people=20, seed=22, scale_sd=0.5, taste_sd=0.5)
        P = O.build(f)["pairs"]
        pid = P.pid.iloc[0]
        c0 = int(P[P.pid == pid].c.median())
        g = f.copy()
        m = (g.pid == pid) & (g.pos >= c0)
        g.loc[m, "r"] = g.loc[m, "r"] * 3 + 7  # rewrite every rating at pos >= c0: the later target of all pairs with c <= c0, both targets when c == c0
        Q = O.build(g)["pairs"]
        a = P[(P.pid == pid) & (P.c <= c0)].reset_index(drop=True)
        b = Q[(Q.pid == pid) & (Q.c <= c0)].reset_index(drop=True)
        cols = ["x_norm", "x_pos", "x_scale", "x_trend", "x_taste", "x_lag"]
        np.testing.assert_allclose(a[cols].to_numpy(), b[cols].to_numpy(), rtol=0, atol=1e-12)
        # the targets did change for some pairs (so the test is not vacuous)
        self.assertTrue(np.any(np.sign(a.dr.to_numpy()) != np.sign(b.dr.to_numpy())))

    def test_ties_counted_and_excluded_identically(self):
        f = SY.make(n_people=15, seed=23)
        f["r"] = f.r.round(0)  # quantised ratings -> many exact ties
        r = O.evaluate(f, None, n_boot=20, n_ctrl=2)
        d = r["design"]
        self.assertGreater(d["rating_ties_excluded"], 0)
        self.assertEqual(d["pairs_total"], d["rating_ties_excluded"] + d["untied_pairs"])

    def test_insufficient_design_is_a_status(self):
        f = SY.make(n_people=3, n_themes=2, seed=24)
        f = f[f.pos < 11]
        self.assertEqual(O.evaluate(f, None, n_boot=5, n_ctrl=1)["status"], "insufficient_pairs")


class Simulations(unittest.TestCase):
    def test_A_affine_scale_only_no_ordinal_gain_but_dd_signal(self):
        f = SY.make(seed=1, scale_sd=0.5)
        r = _ev(f)
        self.assertLess(abs(r["contrasts"]["T_vs_REF:acc"]["mean"]), 0.005)
        self.assertLess(abs(r["contrasts"]["B2_vs_B1:acc"]["mean"]), 0.002)
        self.assertEqual(O.decide_l(r)["label"], "individual_ordering_meaningful_gain_excluded")
        dd = O.e23c_scale_challenge(SY.make(seed=11, scale_sd=0.5), CTX, n_boot=100)
        self.assertGreater(dd["contrasts"]["SCALE_SUP_vs_T0"]["ci95"][0], 0)  # DD rewards pure scale

    def test_B_nonlinear_monotone_maps_no_ordinal_gain(self):
        r = _ev(SY.make(seed=2, scale_sd=0.5, nonlinear=True))
        self.assertLess(abs(r["contrasts"]["T_vs_REF:acc"]["mean"]), 0.005)
        self.assertNotEqual(O.decide_l(r)["label"], "individual_ordering_supported")

    def test_C_planted_individual_order_detected(self):
        r = _ev(SY.make(seed=3, scale_sd=0.5, taste_sd=0.6))
        self.assertGreater(r["contrasts"]["T_vs_REF:acc"]["mean"], 0.01)
        self.assertEqual(O.decide_l(r)["label"], "individual_ordering_supported")
        self.assertTrue(r["donor_control"]["passes"])

    def test_D_drift_noise_missingness_no_false_gain(self):
        r = _ev(SY.make(seed=4, scale_sd=0.5, drift_sd=0.15, missing=0.2))
        self.assertLess(r["contrasts"]["T_vs_REF:acc"]["mean"], 0.005)
        self.assertNotEqual(O.decide_l(r)["label"], "individual_ordering_supported")

    def test_E_person_level_physiology_not_read_as_stimulus_specific(self):
        for kind, seed in (("identity", 5), ("scale", 6), ("scale_x_stimulus", 7)):
            r = _ev(SY.make(seed=seed, scale_sd=0.5, phys=kind), SY.PHYS)
            self.assertLess(abs(r["contrasts"]["PH1_vs_T:acc"]["mean"]), 0.005, kind)
            self.assertNotEqual(O.decide_m(r)["label"], "physiology_ordering_gain_supported", kind)

    def test_E_positive_control_interaction_physiology_detected(self):
        r = _ev(SY.make(seed=8, scale_sd=0.5, taste_sd=0.6, phys="interaction"), SY.PHYS)
        self.assertGreater(r["contrasts"]["PH1_vs_T:acc"]["mean"], 0.02)
        self.assertEqual(O.decide_m(r)["label"], "physiology_ordering_gain_supported")
        self.assertTrue(O.decide_m(r)["trial_specific"])


if __name__ == "__main__":
    unittest.main()
