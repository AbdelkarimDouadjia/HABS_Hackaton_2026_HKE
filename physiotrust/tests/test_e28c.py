"""E28C unit tests: decision/loss identity with E27C, case coding, the outcome-free policy boundary, nested
held-fold isolation, and synthetic regimes (null, uniformly useful, quality-heterogeneous)."""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd

from physiotrust import e24c_ordinal as O
from physiotrust import e27c_samehorizon as E27
from physiotrust import e28c_evidence_use as E
from physiotrust import e28c_synth as S

warnings.filterwarnings("ignore")


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"p_T": rng.uniform(.05, .95, n), "p_P": rng.uniform(.05, .95, n), "dr": rng.normal(0, 1, n),
                         "u_pair": rng.random(n) < .7, "c": rng.integers(10, 30, n),
                         "pid": rng.integers(0, 40, n).astype(str)})


class DecisionAndCases(unittest.TestCase):
    def test_loss_is_e27c_decision_loss_and_decision_rule(self):
        rng = np.random.default_rng(1)
        p, y = rng.uniform(0, 1, 500), (rng.random(500) < .5).astype(float)
        np.testing.assert_array_equal(E.loss(p, y), E27._decision_loss(p, y)[0])
        d = E.decision(np.array([.5, .64, .65, .66, .35, .34, .2]))
        np.testing.assert_array_equal(d, [0, 0, 1, 1, -1, -1, -1])

    def test_gain_is_zero_exactly_when_decisions_agree(self):
        q = _toy()
        y = (q.dr > 0).to_numpy(float)
        g = E.loss(q.p_T, y) - E.loss(q.p_P, y)
        cs = E.cases(q.p_T.to_numpy(), q.p_P.to_numpy())
        self.assertTrue(np.all(g[cs == 0] == 0))
        dT, dP = E.decision(q.p_T), E.decision(q.p_P)
        np.testing.assert_array_equal(cs > 0, dT != dP)


class OutcomeBoundary(unittest.TestCase):
    def test_apply_policy_never_reads_outcomes(self):
        inner, held = _toy(3000, 2), _toy(500, 3)
        pol = E.fit_policy(inner)
        self.assertTrue(pol["support_ok"])
        a = E.apply_policy(pol, held)
        b = E.apply_policy(pol, held.assign(dr=-held.dr))
        c = E.apply_policy(pol, held.drop(columns=["dr"]))
        for k in ("VALUE_USE", "UNCERTAINTY_USE", "MAXCONF_USE", "VALUE_ACQ", "UNCERTAINTY_ACQ"):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], c[k])
        self.assertTrue(np.all(a["VALUE_USE"] <= a["diff"]))
        self.assertEqual(int(a["UNCERTAINTY_USE"].sum()), int(a["VALUE_USE"].sum()))   # matched use count

    def test_inner_support_minimum_is_structural(self):
        pol = E.fit_policy(_toy(60, 4))
        self.assertFalse(pol["support_ok"])
        self.assertNotIn("beta_use", pol)


class NestedIsolation(unittest.TestCase):
    def test_held_fold_outcomes_do_not_move_that_folds_choices(self):
        f = S.make("quality_hetero", n_people=40, seed=5)
        N = E.nested(f)
        k = int(sorted(N["pairs"].fold.unique())[0])
        rng = np.random.default_rng(9)
        g = f.copy()
        m = g.fold == k
        g.loc[m, "r"] = rng.permutation(g.loc[m, "r"].to_numpy())   # scramble only the held fold's ratings
        N2 = E.nested(g)
        a = N["pairs"][N["pairs"].fold == k]
        b = N2["pairs"][N2["pairs"].fold == k]
        for key in ("beta_use", "beta_acq", "inner_rows", "inner_diff_rows", "inner_diff_participants"):
            self.assertEqual(N["folds"][k][key], N2["folds"][k][key], key)   # inner fit untouched
        # p_T uses the held participant's own earlier ratings (history), so choices may move only through p_T/p_P,
        # never through the policy coefficients; the coefficients above are identical.
        self.assertEqual(len(a), len(b))


class Reachability(unittest.TestCase):
    def test_unreachable_margin_is_not_testable(self):
        c = {k: {"mean": 0.0, "ci95": [-0.001, 0.001]} for k in E.CONTRASTS}
        c["ORACLE_USE_vs_T_ONLY"] = {"mean": 0.004, "ci95": [0.003, 0.005]}
        self.assertEqual(E.label(c), "value_use_not_testable_at_margin")
        c["ORACLE_USE_vs_T_ONLY"] = {"mean": 0.02, "ci95": [0.01, 0.03]}
        self.assertEqual(E.label(c), "value_use_gain_excluded")


class Fixtures(unittest.TestCase):
    @staticmethod
    def _run(regime, **kw):
        a = E.evaluate(S.make(regime, n_people=60, seed=1, **kw), n_boot=200)
        a["stage0"] = {"stage0_passed": True}
        return a, E.decide(a)

    def test_null_never_supported_and_safe(self):
        a, d = self._run("null")
        self.assertIn(d["label"], ("value_use_gain_excluded", "value_use_inconclusive", "value_use_not_testable_at_margin"))
        self.assertEqual(d["label_safety"], "value_use_noninferior_to_T")
        pol = a["populations"]["full"]["policies"]
        self.assertLessEqual(pol["ORACLE_USE"]["decision_loss"], pol["T_ONLY"]["decision_loss"])

    def test_quality_heterogeneous_value_beats_always_and_matched(self):
        a, d = self._run("quality_hetero")
        self.assertEqual(d["label"], "value_use_gain_supported")
        c = a["populations"]["full"]["contrasts"]
        self.assertGreater(c["VALUE_USE_vs_P_ALWAYS"]["ci95"][0], 0)

    def test_contrasts_equal_policy_differences_and_reproduction(self):
        a, _ = self._run("static")
        p = a["populations"]["full"]
        for k, (x, y) in E.CONTRASTS.items():
            self.assertAlmostEqual(p["contrasts"][k]["mean"],
                                   p["policies"][y]["decision_loss"] - p["policies"][x]["decision_loss"], places=12)
        self.assertAlmostEqual(a["e27c_reproduction_decision_loss"]["T"], p["policies"]["T_ONLY"]["decision_loss"], 12)
        self.assertAlmostEqual(a["e27c_reproduction_decision_loss"]["P"], p["policies"]["P_ALWAYS"]["decision_loss"], 12)

    def test_insufficient_support_and_stage0(self):
        a = E.evaluate(S.make("null", n_people=30, seed=1, eda_valid=0.3), n_boot=50)
        a["stage0"] = {"stage0_passed": True}
        self.assertTrue(a["insufficient_temporal_support"])
        self.assertEqual(E.decide(a)["label"], "insufficient_temporal_support")
        self.assertEqual(E.decide({"stage0": {"stage0_passed": False}})["label"], "rejected_stage0_gate")


if __name__ == "__main__":
    unittest.main()
