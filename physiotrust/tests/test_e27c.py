"""E27C unit tests with realistic ~10-s windows.

Coverage:
- information time: crop-first prefix/suffix perturbation, the rating boundary, and EDA prefix recomputation;
- the old E26C support-gate and wrong-trial witnesses;
- matched T, antisymmetry, ties, missing modalities, held-outcome perturbation;
- synthetic regimes.
"""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd

from physiotrust import e24c_ordinal as O
from physiotrust import e26c_synth as S26
from physiotrust import e26c_temporal as E26
from physiotrust import e27c_samehorizon as E
from physiotrust import e27c_synth as S

warnings.filterwarnings("ignore")
FS = 128.0


def _signals(seconds=60.0, seed=0, hr=70.0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    eda = 3.0e5 + np.cumsum(rng.normal(0, 30, n)) + 2e4 * np.clip((t - 13) / 3, 0, 1)   # rise ~3 s after onset 10
    phase = np.cumsum(np.full(n, hr) / 60 / FS)
    ecg = rng.normal(0, .02, n) + np.exp(-((phase % 1) - .5) ** 2 / (2 * .008 ** 2))
    resp = 3 * np.sin(2 * np.pi * .25 * t) + rng.normal(0, .05, n)
    return {"EDA": eda, "ECG": ecg, "Respiration": resp}


class FakeReader:
    def __init__(self, sig):
        self.keys = list(sig)
        self.sig = sig

    def readSignal(self, ch, f0, ln):
        return np.asarray(self.sig[self.keys[ch]][f0:f0 + ln], float)


def _features(sig, onset=10.0, end=20.25):
    rd = FakeReader(sig)
    meta = {k: (i, FS, len(sig[k]), 1.0) for i, k in enumerate(rd.keys)}
    dur = E.crop_seconds(onset, end)
    return E.clip_features(E._read(rd, meta, "EDA", onset, dur), E._read(rd, meta, "ECG", onset, dur),
                           E._read(rd, meta, "Respiration", onset, dur), dur)


def _same(a, b, cols=None):
    cols = cols or list(a)
    return all((np.isnan(a[k]) and np.isnan(b[k])) or a[k] == b[k] for k in cols)


class InformationTime(unittest.TestCase):
    def test_realistic_10s_window_all_blocks_valid(self):
        r = _features(_signals())
        self.assertAlmostEqual(r["e27_window_seconds"], 10.0)
        self.assertEqual((r["e27_eda_valid"], r["e27_ecg_valid"], r["e27_rsp_valid"]), (1.0, 1.0, 1.0))
        self.assertTrue(all(np.isfinite(r[c]) for c in E.E27_COLS))

    def test_crop_first_prefix_suffix_and_rating_boundary(self):
        base = _signals()
        ref = _features(base)
        for k in base:
            amp = 1e5 if k == "EDA" else 50.0
            for a, b in ((0.0, 10.0 - 1 / FS),          # everything before onset, incl. the 2-s pre-onset window
                         (20.0 + 1 / FS, 60.0),         # after the crop: end-guard, rating period, later trials
                         (20.25 - .05, 25.0)):          # the rating boundary itself
                s = {m: v.copy() for m, v in base.items()}
                s[k][int(a * FS):int(b * FS)] += amp
                self.assertTrue(_same(ref, _features(s)), (k, a, b))

    def test_within_window_change_changes_features(self):
        base = _signals()
        s = {m: v.copy() for m, v in base.items()}
        s["EDA"][int(15 * FS):int(17 * FS)] += 4e4
        self.assertFalse(_same(_features(base), _features(s), E.EDA_BLOCK))

    def test_eda_bins_causal_and_prefix_recomputation(self):
        base = _signals()
        rd = FakeReader(base)
        meta = {k: (i, FS, len(base[k]), 1.0) for i, k in enumerate(rd.keys)}
        full, _ = E.eda_features(E._read(rd, meta, "EDA", 10.0, 10.0)[0], FS, 10.0)
        pre, ok = E.eda_features(E._read(rd, meta, "EDA", 10.0, 9.6)[0], FS, 9.6)   # features recomputed from a prefix
        self.assertTrue(ok)
        for k in range(4):   # bins ending at <= 8 s are identical when recomputed from the prefix crop
            self.assertEqual(full[E.EDA_LVL[k]], pre[E.EDA_LVL[k]])
            self.assertEqual(full[E.EDA_DRV[k]], pre[E.EDA_DRV[k]])
        self.assertEqual(full["e27_eda_tonic"], pre["e27_eda_tonic"])
        s = {m: v.copy() for m, v in base.items()}          # a late change affects only bins that contain it or later
        s["EDA"][int(15.2 * FS):int(16.0 * FS)] += 5e4
        out, _ = E.eda_features(E._read(FakeReader(s), meta, "EDA", 10.0, 10.0)[0], FS, 10.0)
        for k in range(2):
            self.assertEqual(full[E.EDA_LVL[k]], out[E.EDA_LVL[k]])
        self.assertNotEqual(full[E.EDA_LVL[2]], out[E.EDA_LVL[2]])

    def test_short_windows_and_ecg_beat_rule(self):
        r = _features(_signals(), onset=10.0, end=19.0)      # D = 8.95 < 9.5: no temporal blocks, respiration valid
        self.assertEqual((r["e27_eda_valid"], r["e27_ecg_valid"], r["e27_rsp_valid"]), (0.0, 0.0, 1.0))
        self.assertTrue(all(np.isnan(r[c]) for c in E.EDA_BLOCK + E.ECG_BLOCK))
        sig = _signals(hr=90.0)                              # beats only in the first half of the crop
        noise = np.random.default_rng(9).normal(0, .02, len(sig["ECG"]))
        cut = int(15.2 * FS)
        sig["ECG"][cut:] = noise[cut:]
        r = _features(sig)
        self.assertEqual(r["e27_ecg_valid"], 0.0)            # second half has < 2 valid beats
        b = E.ecg_beats(E._read(FakeReader(sig), {k: (i, FS, len(sig[k]), 1.0) for i, k in enumerate(sig)},
                                "ECG", 10.0, 10.0)[0], FS, 10.0)
        self.assertIsNotNone(b)                              # ...although the static whole-window rule passes

    def test_calibration_units_rejected(self):
        sig = _signals()
        sig["EDA"] = np.full_like(sig["EDA"], 5e6)           # 5 V: outside the calibration table
        self.assertEqual(_features(sig)["e27_eda_valid"], 0.0)


class Witnesses(unittest.TestCase):
    def test_old_e26c_gate_counts_pooled_only_rows_new_gate_does_not(self):
        f = S26.make("null", n_people=12, seed=4)
        f[E26.BIN_COLS] = np.nan                               # no temporal information at all
        old = float(np.mean(np.isfinite(f[E26.E26_COLS].to_numpy(float)).any(axis=1)))
        self.assertEqual(old, 1.0)                            # E26C gate would have reported full "temporal" support
        g = S.make("null", n_people=60, seed=4, eda_valid=0.0)
        sup = E.support(g)
        self.assertEqual(sup["usable_temporal_pairs"], 0)
        self.assertFalse(sup["gate_passed"])
        g2 = S.make("null", n_people=60, seed=4)
        g2.loc[g2.index[::2], "e27_ecg_valid"] = 0.0           # partial: EDA valid but ECG invalid is not usable
        part = E.support(g2)
        self.assertLess(part["usable_temporal_pairs"], E.support(S.make("null", n_people=60, seed=4))["usable_temporal_pairs"])

    def test_old_wrong_trial_can_be_target_or_future_new_donor_cannot(self):
        f = S.make("null", n_people=3, seed=2)
        f26 = f.rename(columns={"e27_hr_median": "e26_hr_all"})
        g = E26.wrong_trial(f26, ["e26_hr_all"])
        s = f26[(f26.pid == f26.pid.iloc[0])].sort_values("pos")
        a, b = s.index[10], s.index[11]                        # adjacent query targets
        self.assertEqual(g.loc[a, "e26_hr_all"], f26.loc[b, "e26_hr_all"])   # wrong(a) IS target b
        last = s.index[-1]
        self.assertEqual(g.loc[last, "e26_hr_all"], f26.loc[s.index[0], "e26_hr_all"])  # cyclic wrap
        d = f.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        u = E.usable_rows(d)
        ia, ib = [], []
        for _, ss in d.groupby(["pid", "day"]):
            q = ss.index[ss.pos >= O.QUERY_FROM].to_numpy()
            for i in range(len(q)):
                for j in range(i + 1, len(q)):
                    ia.append(q[i]); ib.append(q[j])
        ia, ib = np.array(ia), np.array(ib)
        da, db = E.donors(d, ia, ib, u)
        ok = da >= 0
        self.assertGreater(ok.mean(), .9)
        pos = d.pos.to_numpy()
        self.assertTrue(np.all((da[ok] != ia[ok]) & (da[ok] != ib[ok]) & (db[ok] != ia[ok]) & (db[ok] != ib[ok])))
        self.assertTrue(np.all((pos[da[ok]] < pos[ia[ok]]) & (pos[db[ok]] < pos[ib[ok]]) & (da[ok] != db[ok])))
        self.assertTrue(np.all(u[da[ok]] & u[db[ok]]))
        d2 = d.copy()
        d2["r"] = d2["r"].sample(frac=1, random_state=0).to_numpy()   # donors never depend on outcomes
        self.assertTrue(np.array_equal(E.donors(d2, ia, ib, u)[0], da))


class ModelStructure(unittest.TestCase):
    def test_T_arm_reproduces_e24c_build(self):
        f = S.make("null", n_people=30, seed=5)
        mine = E.build(f)["pairs"]
        ref = O.build(f)["pairs"]
        k = ["pid", "day", "va", "vb"]
        m = mine.merge(ref[k + ["p_T"]], on=k, suffixes=("", "_e24c"))
        self.assertEqual(len(m), len(ref))
        self.assertLess(float(np.max(np.abs(m.p_T - m.p_T_e24c))), 1e-12)

    def test_pair_swap_antisymmetry_and_ties(self):
        rng = np.random.default_rng(0)
        X_ = rng.normal(0, 1, (3000, 9))
        y = (rng.random(3000) < 1 / (1 + np.exp(-X_[:, 0]))).astype(float)
        b = E.fit_logistic_ridge(X_, y, np.ones(3000), np.full(9, 1e-3))
        self.assertTrue(np.allclose(O.predict(X_, b) + O.predict(-X_, b), 1.0, atol=1e-12))
        loss, act = E._decision_loss(np.array([.5, .5]), np.array([1.0, 0.0]), cost=.6)
        self.assertTrue(np.allclose(loss, .5) and act.all())   # an exact prediction tie counts as half an error
        P = pd.DataFrame({"p_X": [.5, .7], "dr": [1.0, -1.0]})
        acc, _ = O._scores(P, "X")
        self.assertEqual(acc.tolist(), [.5, 0.0])

    def test_missing_block_delta_is_zero_and_order_preserved(self):
        f = S.make("null", n_people=8, seed=3).sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        f.loc[0, "e27_eda_valid"] = 0.0
        Z = E._row_blocks(f)
        self.assertTrue(np.isnan(Z["S"][0, :3]).all() and np.isfinite(Z["S"][0, 3:]).all())
        d = E._delta(Z["P"], np.array([0]), np.array([1]))
        self.assertTrue(np.all(d[0, :10] == 0.0))
        row = Z["P"][1]
        self.assertTrue(np.array_equal(np.sort(row[:5]), Z["O"][1, :5]))   # O = sorted values of P (same multiset)

    def test_physiology_never_reads_ratings_and_held_outcomes_do_not_move_predictions(self):
        f = S.make("temporal", n_people=40, seed=6, kappa=.6)
        g = f.copy()
        g["r"] = g["r"].sample(frac=1, random_state=1).to_numpy()
        a, b = E._row_blocks(f), E._row_blocks(g)
        self.assertTrue(all(np.array_equal(a[k], b[k], equal_nan=True) for k in a))
        self.assertEqual(E.support(f), E.support(g))
        h = f.copy()                                           # perturb the LAST row of every held (fold 0) session
        last = h[h.fold == 0].groupby(["pid", "day"]).pos.transform("max")
        idx = last.index[h.loc[last.index, "pos"] == last]
        h.loc[idx, "r"] = h.loc[idx, "r"] + 50.0
        B1, B2 = E.build(f), E.build(h)
        self.assertEqual(B1["coefs"][0], B2["coefs"][0])        # the held fold never enters its own fit
        k = ["pid", "day", "va", "vb"]
        m = B1["pairs"][B1["pairs"].fold == 0].merge(B2["pairs"][B2["pairs"].fold == 0], on=k, suffixes=("", "_2"))
        for arm in E.ARMS:
            self.assertLess(float(np.max(np.abs(m[f"p_{arm}"] - m[f"p_{arm}_2"]))), 1e-12)


class Fixtures(unittest.TestCase):
    @staticmethod
    def _run(regime, **kw):
        a = E.evaluate(S.make(regime, n_people=60, seed=1, kappa=0.6, **kw), n_boot=200)
        a["stage0"] = {"stage0_passed": True}
        return a, E.decide(a)

    def test_null(self):
        _, d = self._run("null")
        self.assertIn(d["label_temporal"], ("temporal_order_gain_excluded", "temporal_order_inconclusive"))
        self.assertIn(d["label_physiology"], ("same_horizon_physiology_gain_excluded", "same_horizon_physiology_inconclusive"))

    def test_static_physiology_is_not_temporal(self):
        a, d = self._run("static")
        self.assertEqual(d["label_physiology"], "same_horizon_physiology_gain_supported")
        self.assertNotEqual(d["label_temporal"], "temporal_order_gain_supported")

    def test_distributional_information_goes_to_O_not_P(self):
        a, d = self._run("distribution")
        self.assertGreater(a["populations"]["u"]["contrasts"]["O_vs_S:acc"]["ci95"][0], 0)
        self.assertNotEqual(d["label_temporal"], "temporal_order_gain_supported")

    def test_planted_temporal_order_detected(self):
        a, d = self._run("temporal")
        self.assertEqual(d["label_temporal"], "temporal_order_gain_supported")
        self.assertEqual(d["label"], d["label_temporal"])

    def test_insufficient_support_is_structural(self):
        a = E.evaluate(S.make("temporal", n_people=40, seed=1, eda_valid=0.3), n_boot=50)
        a["stage0"] = {"stage0_passed": True}
        self.assertTrue(a["insufficient_temporal_support"])
        self.assertNotIn("populations", a)
        self.assertEqual(E.decide(a)["label"], "insufficient_temporal_support")

    def test_stage0_gate_first(self):
        self.assertEqual(E.decide({"stage0": {"stage0_passed": False}})["label"], "rejected_stage0_gate")


if __name__ == "__main__":
    unittest.main()
