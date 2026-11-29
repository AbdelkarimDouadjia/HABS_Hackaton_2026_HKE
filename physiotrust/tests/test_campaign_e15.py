"""Synthetic tests for Campaign E15 (individual response after stimulus, session and acquisition) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e15 as C15
from physiotrust import score_e15 as S15
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


def sessions(n=150, person=1.0, session=1.0, noise=3.0, seed=1, trials=40):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        a = rng.normal(0, person)
        for day in (1, 2):
            g = rng.normal(0, session)
            for o in range(1, trials + 1):
                rows.append({"participant_id": f"P{p}", "day": day, "cohort": str(2 + p % 3), "order": o,
                             "r": a + g + rng.normal(0, noise)})
    d = pd.DataFrame(rows)
    return C15.session_table(d, d.r)


def boot(s, seed=0, n=300):
    people = np.array(sorted(s.pid.unique()))
    return np.random.default_rng(seed).integers(0, len(people), size=(n, len(people))), people


class Units(unittest.TestCase):
    def test_fast_statistics_equal_the_pandas_definition(self):
        s = sessions()
        a = C15.analyse_target(s, 7, full=False)
        c = C15._center(s, ["all", "early", "late"])
        d1, d2 = c[c.day == 1].set_index("pid")["all"], c[c.day == 2].set_index("pid")["all"]
        self.assertAlmostEqual(a["rho_cd"], C15._corr(d1.loc[d2.index], d2), places=12)
        self.assertAlmostEqual(a["rho_ws"], C15._sb(C15._corr(c.early, c.late)), places=12)

    def test_null_person_effect_is_not_called_persistent(self):
        s0 = sessions(person=0.0, seed=4)
        a = C15.analyse_target(s0, 9, *boot(s0))
        self.assertGreater(a["rho_cd_perm_p"], C15.ALPHA)
        self.assertFalse(C15._h1_pass({k: v for k, v in a.items() if not k.startswith("_")}))
        s1 = sessions(person=1.0, seed=5)
        b = C15.analyse_target(s1, 9, *boot(s1))
        self.assertTrue(C15._h1_pass({k: v for k, v in b.items() if not k.startswith("_")}))

    def test_session_effect_raises_the_session_specific_share(self):
        lo = C15.analyse_target(sessions(session=0.0, seed=6), 3, full=False)["session_specific_share"]
        hi = C15.analyse_target(sessions(session=2.0, seed=6), 3, full=False)["session_specific_share"]
        self.assertLess(lo, hi)

    def test_cohort_offsets_are_removed_by_centering(self):
        s = sessions(person=0.0, seed=8)
        s.loc[s.cohort == "2", "all"] += 3.0  # a shared cohort offset (e.g. acquisition) on both days
        a = C15.analyse_target(s, 3, full=False)
        self.assertLess(abs(a["rho_cd"]), 0.3)
        self.assertGreater(a["rho_cd_uncentered"], 0.45)  # expected about 2 / (2 + 1.225) = 0.62


class ReviewFixes(unittest.TestCase):
    def test_joint_bootstrap_shares_people_across_targets(self):
        s = sessions(seed=11)
        picks, people = boot(s, seed=3, n=50)
        a = C15.analyse_target(s, 1, picks, people)
        b = C15.analyse_target(s, 2, picks, people)  # different permutation seed, same picks
        np.testing.assert_array_equal(a["_boot_S"], b["_boot_S"])
        self.assertEqual(a["rho_cd_ci95"], b["rho_cd_ci95"])

    def test_decide_is_type_safe_and_h2_unstable(self):
        node = {"people_both_days": 100, "rho_cd_perm_p": None, "rho_cd_ci95": [None, None]}
        a = {"targets": {t: {"R": node, "R_plus": node} for t in C15.TARGETS},
             "H2_delta": {"status": "computed", "delta_ci95": [None, None]}, "H4": {"status": "not_evaluated"}}
        d = C15.decide(a)
        self.assertEqual((d["H1"], d["H2"], d["H3"], d["H4"]),
                         ("no_person_stable_signal_detected", "insufficient", "not_evaluated", "not_evaluated"))
        a["H2_delta"] = {"status": "unstable", "delta_ci95": [0.1, 0.2]}
        self.assertEqual(C15.decide(a)["H2"], "unstable")

    def test_residuals_exclude_own_participant_and_ignore_ratings(self):
        rng = np.random.default_rng(0)
        rows = []
        for p in range(30):
            for o in range(1, 13):
                rows.append({"participant_id": f"P{p:03d}", "day": 1, "cohort": "2", "order": o, "exposure": 1,
                             "video": f"v{o}", "theme": "t", "rating_arousal": rng.integers(1, 10),
                             "rating_valence": rng.integers(1, 10),
                             **{t: rng.normal() for t in C15.TARGETS}})
        f = pd.DataFrame(rows)
        R, RP = C15.residuals(f, {"seed": 3})
        f2 = f.copy()
        f2.loc[f2.participant_id == "P000", "rating_arousal"] = 9  # changing ratings must not change R
        R2, _ = C15.residuals(f2, {"seed": 3})
        pd.testing.assert_frame_equal(R, R2)
        f3 = f.copy()
        f3.loc[f3.participant_id == "P000", C15.TARGETS[0]] += 100.0  # own trials must not enter own stimulus mean
        R3, _ = C15.residuals(f3, {"seed": 3})
        others = f.participant_id != "P000"
        folds = C15.sm.folds(f, C15.FOLDS, "e15-residual", 3)
        same_fold = others & folds.eq(folds[f.participant_id == "P000"].iloc[0])
        t0 = C15.TARGETS[0]  # compare before the fixed full-frame normalizer, which the outlier rescales by a constant
        u = R.loc[same_fold, t0] * C15.sm.scale_for(f)[0]
        u3 = R3.loc[same_fold, t0] * C15.sm.scale_for(f3)[0]
        np.testing.assert_allclose(u.to_numpy(), u3.to_numpy(), rtol=0, atol=1e-9)
        self.assertTrue(RP.notna().any().any())

    def test_alias_and_duplicate_sessions_fail_closed(self):
        f = pd.DataFrame({"participant_id": ["P1", "P1"], "day": [1, 2], "cohort": ["2", "3"], "order": [1, 1],
                          "exposure": [1, 1]})
        with self.assertRaises(C15.Refused):
            C15.analyse(f)
        g = pd.DataFrame({"participant_id": ["P1", "P1"], "day": [1, 1], "cohort": ["2", "2"], "order": [3, 3],
                          "exposure": [1, 1]})
        with self.assertRaisesRegex(C15.Refused, "duplicate_order"):
            C15.analyse(g)

    def test_structure_reports_power_and_coarse_sizes(self):
        tabs = {t: sessions(n=60, seed=20 + i, trials=12) for i, t in enumerate(C15.TARGETS[:3])}
        old = (C15.NULL_SIMS, C15.POWER_SIMS, C15.GMM_INIT)
        C15.NULL_SIMS, C15.POWER_SIMS, C15.GMM_INIT = 10, 5, 2
        try:
            st = C15.structure(tabs, C15.TARGETS[:3])
        finally:
            C15.NULL_SIMS, C15.POWER_SIMS, C15.GMM_INIT = old
        self.assertEqual(st["status"], "computed")
        self.assertTrue(0.0 <= st["power_two_clusters_2sd"] <= 1.0)
        self.assertEqual(st["day_split_people"], 60)
        self.assertTrue(st["cluster_sizes"] is None or all(c == "<5" or c >= 5 for c in st["cluster_sizes"]))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=48)
        cls.receipt = C15.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        a = r["E15"]["analysis"]
        self.assertEqual(set(a["targets"]), set(C15.TARGETS))
        text = (self.out / C15.REPORT).read_text(encoding="utf-8")
        for bad in ("participant_id", "_boot_", '"pid"'):
            self.assertNotIn(bad, text)
        self.assertTrue((self.out / "SHA256SUMS.txt").exists())

    def test_scorer_rederives_labels_and_refuses_tampering(self):
        d = S15.score(self.receipt, allow_fixture=True)
        if self.receipt["E15"]["decisions"]["H1"] == "insufficient":
            self.assertIn("H1:insufficient_is_not_a_scored_outcome", d["problems"])
        else:
            self.assertEqual(d["status"], "scored", d)
        bad = json.loads(json.dumps(self.receipt))
        bad["E15"]["decisions"]["H2"] = "made_up"
        self.assertIn("H2:stored_label_mismatch", S15.score(bad, allow_fixture=True)["problems"])
        self.assertEqual(S15.score(self.receipt)["status"], "refused")


if __name__ == "__main__":
    unittest.main()
