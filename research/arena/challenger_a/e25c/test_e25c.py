"""E25C exact invariance + adversarial fixture tests (software validation only).

    python -B research/arena/challenger_a/e25c/test_e25c.py
"""
from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import e25c_rank as R  # noqa: E402
import e25c_synth as SY  # noqa: E402

ARMS = list(R.ARMS)
KEY = ["pid", "day", "va", "vb"]


def _probs(f):
    P = R.build(f)["pairs"].sort_values(KEY).reset_index(drop=True)
    return P


def _ev(f, **kw):
    return R.evaluate(f, n_boot=kw.get("n_boot", 200), n_perm=kw.get("n_perm", 2))


class Invariance(unittest.TestCase):
    """Full-pipeline invariance: identical probabilities (bit-exact) under strictly increasing per-session maps."""

    @classmethod
    def setUpClass(cls):
        cls.f = SY.make(n_people=30, n_themes=12, seed=11, taste_sd=0.4, consistency_sd=0.5, missing=0.2,
                        quantize=0.25)
        cls.P0 = _probs(cls.f)

    def _same(self, g):
        P1 = _probs(g)
        self.assertEqual(len(P1), len(self.P0))
        self.assertTrue((P1[KEY].to_numpy() == self.P0[KEY].to_numpy()).all())
        np.testing.assert_array_equal(P1.y.to_numpy(), self.P0.y.to_numpy())
        for a in ARMS:
            np.testing.assert_array_equal(P1["p_" + a].to_numpy(), self.P0["p_" + a].to_numpy(), err_msg=a)

    def test_all_sessions_transformed(self):
        self._same(SY.monotone_transform(self.f, seed=1))

    def test_training_only_transformed(self):
        for fold in range(5):
            g = self.f.copy()
            for k in range(5):
                if k != fold:
                    g = SY.monotone_transform(g, seed=10 + k, fold=k)
            self._same(g)
            break

    def test_held_support_and_targets_transformed(self):
        self._same(SY.monotone_transform(self.f, seed=3, fold=0))

    def test_ties_preserved_and_counted(self):
        self.assertGreater(int((self.P0.y == 0.5).sum()), 0)

    def test_target_magnitude_only(self):
        """Change only a held target rating's magnitude keeping its within-session order: no prediction changes."""
        g = self.f.copy()
        s = g[(g.fold == 0)].groupby(["pid", "day"]).groups
        for ix in s.values():                         # a session whose top rating is unique (quantized fixture)
            r = g.loc[ix, "r"].to_numpy(float)
            if int((r == r.max()).sum()) == 1:
                break
        else:
            self.skipTest("no session with a unique maximum")
        j = int(np.argmax(r))
        r2 = r.copy(); r2[j] = r[j] + 100.0          # the top-rated clip stays top-rated
        g.loc[ix, "r"] = r2
        self._same(g)


class Fixtures(unittest.TestCase):
    """Adversarial fixtures (decision labels on synthetic data validate software only)."""

    def test_A_affine_scale_no_order_signal(self):
        r = _ev(SY.make(n_people=50, seed=21, scale=True))
        self.assertNotEqual(R.decide(r)["label"], "personal_ordering_increment_supported")
        self.assertLess(abs(r["contrasts"]["RT_vs_RC:acc"]["mean"]), 0.01)

    def test_B_nonlinear_no_order_signal(self):
        r = _ev(SY.make(n_people=50, seed=22, scale=True, nonlinear=True))
        self.assertNotEqual(R.decide(r)["label"], "personal_ordering_increment_supported")

    def test_C_planted_theme_taste_detected(self):
        r = _ev(SY.make(n_people=60, seed=23, taste_sd=0.9, scale=True, nonlinear=True))
        self.assertGreater(r["contrasts"]["RT_vs_RC:acc"]["ci95"][0], 0)
        self.assertGreater(r["contrasts"]["RT_vs_RC:ll_reduction"]["ci95"][0], 0)
        self.assertGreater(r["contrasts"]["RT_vs_RC:acc"]["mean"], r["control"]["mean_acc_RTperm_minus_RC"])

    def test_D_consistency_only(self):
        r = _ev(SY.make(n_people=60, seed=24, consistency_sd=0.8, scale=True))
        self.assertGreater(r["contrasts"]["RC_vs_R0:ll_reduction"]["ci95"][0], 0)       # confidence value
        self.assertLess(abs(r["contrasts"]["RC_vs_R0:acc"]["mean"]), 0.005)              # no reordering
        self.assertNotEqual(R.decide(r)["label"], "personal_ordering_increment_supported")

    def test_E_drift_not_taste(self):
        r = _ev(SY.make(n_people=50, seed=25, drift_sd=0.6, scale=True))
        self.assertNotEqual(R.decide(r)["label"], "personal_ordering_increment_supported")

    def test_F_sparse_exposure_runs(self):
        r = _ev(SY.make(n_people=40, seed=26, missing=0.5, taste_sd=0.5))
        self.assertGreater(r["design"]["pairs_total"], 0)
        self.assertTrue(all(np.isfinite(v["log_loss_tie_split"]) for v in r["arms"].values()))

    def test_G_ties_in_primary_loss(self):
        r = _ev(SY.make(n_people=40, seed=27, quantize=0.8))
        self.assertGreater(r["design"]["ties"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
