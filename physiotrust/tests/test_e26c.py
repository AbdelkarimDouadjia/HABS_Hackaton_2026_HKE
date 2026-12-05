"""E26C unit tests: crop-first information time, causality, matched T reference, antisymmetry, controls and fixtures."""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd

from physiotrust import e24c_ordinal as O
from physiotrust import e26c_synth as S
from physiotrust import e26c_temporal as E

warnings.filterwarnings("ignore")
FS = 128.0


def _signals(seconds=80.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    eda = 3.0e5 + np.cumsum(rng.normal(0, 30, n)) + 2e4 * np.clip((t - 20) / 4, 0, 1)
    phase = np.cumsum(np.full(n, 70.0) / 60 / FS)
    ecg = rng.normal(0, .02, n) + np.exp(-((phase % 1) - .5) ** 2 / (2 * .008 ** 2))
    resp = 3 * np.sin(2 * np.pi * .25 * t) + rng.normal(0, .05, n)
    return {"EDA": eda, "ECG": ecg, "Respiration": resp}


class FakeReader:
    def __init__(self, sig):
        self.keys = list(sig)
        self.sig = sig

    def readSignal(self, ch, f0, ln):
        return np.asarray(self.sig[self.keys[ch]][f0:f0 + ln], float)


def _features(sig, onset=10.0, end=40.0):
    rd = FakeReader(sig)
    meta = {k: (i, FS, len(sig[k]), 1.0) for i, k in enumerate(rd.keys)}
    dur = min(end - onset - E.END_GUARD, E.MAX_SECONDS)
    return E.clip_features(E._read(rd, meta, "EDA", onset - E.EDA_PRE, dur + E.EDA_PRE),
                           E._read(rd, meta, "ECG", onset, dur), E._read(rd, meta, "Respiration", onset, dur), dur)


def _same(a, b):
    return all((np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k] for k in a)


class InformationTime(unittest.TestCase):
    def test_crop_first_suffix_and_prefix_perturbation(self):
        base = _signals()
        ref = _features(base)
        self.assertTrue(all(np.isfinite(ref[c]) for c in E.E26_COLS), [c for c in E.E26_COLS if not np.isfinite(ref[c])])
        for k in base:
            s = {m: v.copy() for m, v in base.items()}
            s[k][int(40.0 * FS):] += 1e5 * (k == "EDA") + 50 * (k != "EDA")   # after clip end (incl. rating period)
            self.assertTrue(_same(ref, _features(s)), k)
            s = {m: v.copy() for m, v in base.items()}
            s[k][:int((10.0 - E.EDA_PRE) * FS) - 1] += 1e5 * (k == "EDA") + 50 * (k != "EDA")  # before the crop
            self.assertTrue(_same(ref, _features(s)), k)

    def test_within_window_changes_features(self):
        base = _signals()
        s = {m: v.copy() for m, v in base.items()}
        s["EDA"][int(25 * FS):int(30 * FS)] += 4e4
        self.assertFalse(_same(_features(base), _features(s)))

    def test_eda_bins_causal_at_bin_level(self):
        base = _signals()
        ref = _features(base)
        s = {m: v.copy() for m, v in base.items()}
        last_bin_start = 10.0 + (40.0 - 10.0 - E.END_GUARD) * 5 / 6 + 0.1
        s["EDA"][int(last_bin_start * FS):int(39.9 * FS)] += 5e4
        out = _features(s)
        for i in range(5):
            self.assertEqual(ref[f"e26_eda_lvl_{i}"], out[f"e26_eda_lvl_{i}"])
            self.assertEqual(ref[f"e26_eda_drv_{i}"], out[f"e26_eda_drv_{i}"])
        self.assertNotEqual(ref["e26_eda_lvl_5"], out["e26_eda_lvl_5"])

    def test_short_window_is_missing(self):
        out = _features(_signals(), onset=10.0, end=21.0)
        self.assertTrue(all(np.isnan(out[c]) for c in E.E26_COLS))

    def test_physiology_preprocessing_never_reads_ratings(self):
        f = S.make("temporal", n_people=12, seed=3)
        g = f.copy()
        g["r"] = g["r"].sample(frac=1, random_state=0).to_numpy()
        tr, te = f[f.fold != 0], f[f.fold == 0]
        tr2, te2 = g[g.fold != 0], g[g.fold == 0]
        cols = E.STATIC_BODY + E.E26_COLS
        for (a1, b1), (a2, b2) in ((E._standardise(tr, te, cols), E._standardise(tr2, te2, cols)),):
            for c in cols:
                self.assertTrue(np.array_equal(a1[c], a2[c]) and np.array_equal(b1[c], b2[c]))
        self.assertTrue(np.array_equal(E.bin_permutations(f), E.bin_permutations(g)))


class ModelStructure(unittest.TestCase):
    def test_antisymmetric_pair_model(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (4000, 7))
        y = (rng.random(4000) < 1 / (1 + np.exp(-X[:, 0]))).astype(float)
        b = E.fit_logistic_ridge(X, y, np.ones(4000), np.full(7, 1e-3))
        self.assertTrue(np.allclose(O.predict(X, b) + O.predict(-X, b), 1.0, atol=1e-12))

    def test_T_arm_reproduces_e24c_build(self):
        f = S.make("null", n_people=30, seed=5)
        mine = E.build(f)["pairs"]
        ref = O.build(f)["pairs"]
        k = ["pid", "day", "va", "vb"]
        m = mine.merge(ref[k + ["p_T"]], on=k, suffixes=("", "_e24c"))
        self.assertEqual(len(m), len(ref))
        self.assertLess(float(np.max(np.abs(m.p_T - m.p_T_e24c))), 1e-12)

    def test_permutation_preserves_bin_multiset_and_shares_across_modalities(self):
        f = S.make("temporal", n_people=6, seed=2)
        g = E.permuted_bins(f)
        for k in E.BIN_KINDS:
            c = [f"e26_{k}_{i}" for i in range(E.N_BINS)]
            self.assertTrue(np.allclose(np.sort(f[c].to_numpy(), 1), np.sort(g[c].to_numpy(), 1)))
        perm = E.bin_permutations(f)
        self.assertGreater(np.mean(np.any(perm != np.arange(E.N_BINS), axis=1)), .9)

    def test_wrong_trial_is_same_session_other_row(self):
        f = S.make("null", n_people=4, seed=1)
        g = E.wrong_trial(f, ["e26_hr_all"])
        for (_, _), s in f.sort_values(["pid", "day", "pos"]).groupby(["pid", "day"]):
            self.assertTrue(np.array_equal(g.loc[s.index, "e26_hr_all"].to_numpy(), np.roll(s.e26_hr_all.to_numpy(), -1)))


class Fixtures(unittest.TestCase):
    @staticmethod
    def _run(regime, **kw):
        a = E.evaluate(S.make(regime, n_people=60, seed=1, kappa=0.6, **kw), n_boot=200)
        a["stage0"] = {"stage0_passed": True}
        return a, E.decide(a)["label"]

    def test_null_physiology_not_supported(self):
        a, lab = self._run("null")
        self.assertIn(lab, ("temporal_physiology_ordering_gain_excluded", "inconclusive"))

    def test_planted_temporal_detected_and_specific(self):
        a, lab = self._run("temporal")
        self.assertEqual(lab, "temporal_physiology_ordering_gain_supported")

    def test_planted_pooled_not_temporal_specific(self):
        a, lab = self._run("pooled")
        self.assertEqual(lab, "physiology_ordering_gain_not_temporal_specific")
        self.assertGreater(a["contrasts"]["PS_vs_T:acc"]["ci95"][0], 0)

    def test_insufficient_temporal_support_is_a_label(self):
        a = E.evaluate(S.make("null", n_people=20, seed=1, missing_phys=0.7), n_boot=50)
        a["stage0"] = {"stage0_passed": True}
        self.assertEqual(E.decide(a)["label"], "insufficient_temporal_support")

    def test_stage0_gate_first(self):
        self.assertEqual(E.decide({"stage0": {"stage0_passed": False}})["label"], "rejected_stage0_gate")


if __name__ == "__main__":
    unittest.main()
