"""E23C targeted adversarial tests: additive identity, taste-vs-drift recovery, information time, availability,
exact wrong-person C1 versus brute-force enumeration, first-exposure semantics."""
from __future__ import annotations

import itertools
import unittest

import numpy as np
import pandas as pd

from physiotrust import e22_calibration as E22
from physiotrust import e23c_interaction as E
from physiotrust.raw import extract as X


def synth(seed=0, people=30, n_videos=60, per=24, taste_sd=0.0, drift_sd=0.0, folds=5, days=1):
    rng = np.random.default_rng(seed)
    themes = [f"t{v // 3}" for v in range(n_videos)]
    c = rng.normal(0, 1.0, n_videos)
    rows = []
    for p in range(people):
        a = rng.normal(0, 1.2)
        tau = rng.normal(0, taste_sd, n_videos // 3)
        for d in range(1, days + 1):
            vids = rng.choice(n_videos, per, replace=False) if d == 1 else rng.choice(n_videos, per, replace=False)
            walk = np.cumsum(rng.normal(0, drift_sd, per))
            for k, v in enumerate(vids):
                r = 5 + a + c[v] + tau[v // 3] + walk[k] + rng.normal(0, 0.8)
                rows.append({"pid": f"P{p:03d}", "day": d, "video": f"v{v:03d}", "theme": themes[v], "order": k,
                             "r": float(np.round(np.clip(r, 1, 9), 2)), "ctx_order": float(k), "ctx_day": float(d),
                             "ctx_duration": 30.0, "ctx_exposure": 1.0})
    f = pd.DataFrame(rows).drop_duplicates(["pid", "video"], keep="first")
    f = f.sort_values(["pid", "day", "order"]).reset_index(drop=True)
    f["pos"] = f.groupby(["pid", "day"]).cumcount()
    f["fold"] = f.pid.map({p: i % folds for i, p in enumerate(sorted(f.pid.unique()))})
    for c in X.FEATURES:  # physiology absent in label-level fixtures (E22 code path zeroes all-NaN columns)
        f[c] = np.nan
    return f


class Identity(unittest.TestCase):
    def test_additive_predictors_are_exact_ties(self):
        f = synth(1, taste_sd=0.5)
        r = E.evaluate(f, E.CTX_L, None, n_boot=20)
        self.assertEqual(r["status"], "computed")
        self.assertLess(r["dd"]["cal5_identity_max_abs_dev"], 1e-12)
        self.assertAlmostEqual(r["dd"]["arm_mean_dd_concordance"]["CAL5"], 0.5, places=12)
        self.assertGreater(r["dd"]["untied_quadruples"], 100)


class TasteVersusDrift(unittest.TestCase):
    def test_planted_taste_recovered_and_specific(self):
        r = E.evaluate(synth(2, people=40, taste_sd=1.0), E.CTX_L, None, n_boot=50)
        c = r["dd"]["contrasts"]
        self.assertGreater(c["TASTE_minus_T0"]["mean"], 0.02)
        self.assertGreater(c["TASTE_minus_DRIFT"]["mean"], 0.02)
        self.assertLess(abs(r["wp_taste_control"]["mean_over_draws"] - 0.5), 0.02)

    def test_pure_drift_is_not_called_taste(self):
        r = E.evaluate(synth(3, people=40, taste_sd=0.0, drift_sd=0.4), E.CTX_L, None, n_boot=50)
        c = r["dd"]["contrasts"]
        self.assertLess(c["TASTE_minus_DRIFT"]["mean"], 0.0 + 0.01)

    def test_null_taste_near_half(self):
        r = E.evaluate(synth(4, people=40), E.CTX_L, None, n_boot=50)
        self.assertLess(abs(r["dd"]["arm_mean_dd_concordance"]["TASTE"] - 0.5), 0.02)


class InformationTime(unittest.TestCase):
    def test_held_later_ratings_do_not_move_earlier_predictions(self):
        f = synth(5, taste_sd=0.8)
        base = E.predictions(f, E.CTX_L, None).set_index(["pid", "video"])
        g = f.copy()
        tgt = g[(g.fold == 0)].groupby(["pid", "day"]).pos.transform("max") == g[(g.fold == 0)].pos
        idx = tgt[tgt].index
        g.loc[idx, "r"] = g.loc[idx, "r"] + 4.0  # each held participant's LAST rating
        pert = E.predictions(g, E.CTX_L, None).set_index(["pid", "video"])
        held = base[base.fold == 0].index
        cols = ["T0", "T0DC", "TASTE", "DRIFT", "CAL5", "off", "ctx_norm"]
        changed_rows = set(map(tuple, f.loc[idx, ["pid", "video"]].to_numpy()))
        keep = [k for k in held if k not in changed_rows]
        np.testing.assert_allclose(base.loc[keep, cols].to_numpy(float), pert.loc[keep, cols].to_numpy(float))

    def test_training_outcomes_legitimately_move_norms(self):
        f = synth(6)
        g = f.copy()
        g.loc[g.fold == 1, "r"] += 2.0
        a = E.predictions(f, E.CTX_L, None)
        b = E.predictions(g, E.CTX_L, None)
        self.assertFalse(np.allclose(a[a.fold == 0].ctx_norm, b[b.fold == 0].ctx_norm))


class Availability(unittest.TestCase):
    def test_nonfinite_prediction_is_unavailable_not_wrong(self):
        f = synth(7)
        p = E.predictions(f, E.CTX_L, None)
        p.iloc[0, p.columns.get_loc("T0")] = np.nan
        q, rep = E.availability(p, ["T0", "T0DC", "TASTE", "DRIFT", "CAL5"])
        self.assertEqual(rep["unavailable_rows"], 1)
        self.assertEqual(len(q), len(p) - 1)
        self.assertTrue(np.isfinite(q.T0).all())

    def test_e22_concordance_scores_nan_as_wrong_documented_gap(self):
        # documents the historical E22 behaviour that E23C's availability() closes: NaN difference scores 0, not 0.5
        p = pd.DataFrame({"pid": ["a", "b"], "video": ["v", "v"], "fold": [0, 0], "r": [1.0, 2.0],
                          "theme": ["t", "t"], "A": [np.nan, 1.0]})
        out = E22.concordance(p, ["A"], {}, n_boot=0)
        self.assertEqual(out["arm_mean_concordance"]["A"], 0.0)


class ExactC1(unittest.TestCase):
    def test_exact_expectation_matches_brute_force(self):
        f = synth(8, people=10, n_videos=30, per=14, folds=2, days=2)
        out = E.e22_control_c1(f, n_draws=10)
        # brute force: enumerate every joint shift across all fold x day groups (each group n-1 shifts)
        p = E22.predictions(f)
        offs, groups = {}, []
        for fo in sorted(f.fold.unique()):
            tr, te = f[f.fold != fo], f[f.fold == fo].copy()
            s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
            te["dev"] = te.r - te.video.map(s / n).fillna(float(tr.r.mean()))
            off = te[te.pos < 5].groupby(["pid", "day"]).dev.mean()
            src = te.drop_duplicates(["pid", "day"]).sort_values(["day", "pid"])
            for dy, grp in src.groupby("day"):
                mem = list(grp.pid)
                groups.append((dy, mem, [off[(m, dy)] for m in mem]))
        vals = []
        for shifts in itertools.product(*[range(1, len(m)) for _, m, _ in groups if len(m) > 1]):
            donor = {}
            gi = 0
            for dy, mem, ov in groups:
                if len(mem) < 2:
                    continue
                rolled = np.roll(np.array(ov), shifts[gi]); gi += 1
                for m_, o in zip(mem, rolled):
                    donor[(m_, dy)] = o
            q = p.copy()
            q["CAL5"] = q.ctx_norm + [donor.get((a, b), np.nan) for a, b in zip(q.pid, q.day)]
            vals.append(E22.concordance(q.dropna(subset=["CAL5"]), ["CAL5"], {}, n_boot=0)["arm_mean_concordance"]["CAL5"])
        self.assertAlmostEqual(out["exact_expectation_all_nonself_shifts"], float(np.mean(vals)), places=10)

    def test_dispatched_shift_definition_never_self(self):
        f = synth(9, people=12, folds=2, days=2)
        for k in range(1, 6):
            a = E22.predictions(f)
            b = E22.predictions(f, wrong_person=k)
            same = (a.set_index(["pid", "video"]).off == b.set_index(["pid", "video"]).off.reindex(a.set_index(["pid", "video"]).index))
            self.assertLess(same.mean(), 0.2)


class FirstExposure(unittest.TestCase):
    def test_first_invalid_later_valid_selects_later_valid(self):
        t = [{"participant_id": "P1", "video": "v1", "day": 1, "order": 1, "exposure": 1, "rating_arousal": 5.0,
              "gfp_segments": []},
             {"participant_id": "P1", "video": "v1", "day": 2, "order": 3, "exposure": 2, "rating_arousal": 7.0,
              "gfp_segments": [np.zeros(2)]}]
        f = E22.frame(t)
        self.assertEqual(len(f), 1)
        self.assertEqual(float(f.r.iloc[0]), 7.0)  # E20/E22 policy is FIRST VALID exposure (documented)
        self.assertEqual(E.first_exposure_audit(t)["first_invalid_later_valid_cells"], 1)


if __name__ == "__main__":
    unittest.main()


class Oracle(unittest.TestCase):
    def test_dd_sign_oracle(self):
        f = synth(10, taste_sd=0.5)
        p = E.predictions(f, E.CTX_L, None)
        q, _ = E.availability(p, ["T0"])
        dd = E.DD(q.reset_index(drop=True))
        r = dd.q.r.to_numpy(float)
        self.assertEqual(float((dd.w0 * dd.scores(r)).sum()), 1.0)
        self.assertEqual(float((dd.w0 * dd.scores(-r)).sum()), 0.0)
        self.assertAlmostEqual(float((dd.w0 * dd.scores(np.zeros_like(r))).sum()), 0.5)


class PinnedProtocol(unittest.TestCase):
    def test_scorer_pin_equals_frozen_file(self):
        import hashlib
        from pathlib import Path
        from physiotrust.verify import score_e23c as S
        lf = hashlib.sha256((Path(E.__file__).parent / "FREEZE_E23C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(S.PINNED_PROTOCOL_LF_SHA256, lf)
