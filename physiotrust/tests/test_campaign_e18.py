"""Synthetic tests for Campaign E18 (individual reactivity reproducibility) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e18 as C18
from physiotrust import score_e18 as S18
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


def world(n=100, rho=0.6, gain_sd=0.0, react_sd=0.5, seed=0, videos=200):
    rng = np.random.default_rng(seed)
    va = rng.normal(size=videos)
    rows = []
    for p in range(n):
        g = np.exp(rng.normal(0, gain_sd))
        z1 = rng.normal()
        z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.normal()
        lvl = rng.normal()
        for day, z in ((1, z1), (2, z2)):
            b = 1.0 + react_sd * z
            for o, v in enumerate(rng.choice(videos, 40, replace=False), 1):
                y = g * (lvl + b * va[v] + rng.normal())
                rows.append({"participant_id": f"P{p}", "day": day, "cohort": str(2 + p % 2), "order": o, "marker": o,
                             "exposure": 1, "theme": "t", "video": f"v{v}",
                             "rating_arousal": float(np.clip(5 + 2 * va[v] + rng.normal(), 1, 9)),
                             **{t: (y if t == "rr_mad" else rng.normal()) for t in C18.TARGETS}})
    return pd.DataFrame(rows)


def run_pathway(f, seed=1):
    A = C18.stimulus_property(f, "rating_arousal", 7)
    people = np.array(sorted(f.participant_id.unique()))
    picks = np.random.default_rng(seed).integers(0, len(people), (150, len(people)))
    old = (C18.PERM, C18.SHUFFLES)
    C18.PERM, C18.SHUFFLES = 300, 10
    try:
        return C18.analyse_pathway(f, A, picks, people, np.random.default_rng(seed), shuffle=True)[0]["rr_mad"]
    finally:
        C18.PERM, C18.SHUFFLES = old


class Units(unittest.TestCase):
    def test_stimulus_property_never_uses_own_participant(self):
        f = world(n=30, seed=3)
        A = C18.stimulus_property(f, "rating_arousal", 7)
        g = f.copy()
        g.loc[g.participant_id == "P0", "rating_arousal"] = 9.0  # P0's own ratings must not move P0's property
        A2 = C18.stimulus_property(g, "rating_arousal", 7)
        p0 = f.participant_id == "P0"
        np.testing.assert_allclose(A[p0].to_numpy(), A2[p0].to_numpy())

    def test_slope_cancels_additive_offsets(self):
        r = np.array([1.0, 2.0, 3.0, 4.0])
        a = np.array([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(C18._slope(r, a)[0], C18._slope(r + 100.0, a)[0])

    def test_recovers_true_reactivity_and_rejects_null(self):
        real = run_pathway(world(rho=0.6, seed=4))
        self.assertTrue(real["h1_pass"])
        self.assertGreater(real["rho_react"], 0.3)
        null = run_pathway(world(react_sd=0.0, seed=5))
        self.assertFalse(null["h1_pass"])
        self.assertLess(abs(null["rho_react"]), 0.3)

    def test_persistent_gain_alone_mimics_reproducible_reactivity(self):
        # The identifiability counterexample: no true reactivity differences, only a person-persistent gain.
        g = run_pathway(world(react_sd=0.0, gain_sd=0.5, seed=6))
        self.assertTrue(g["h1_pass"])
        self.assertGreater(g["rho_react"], 0.6)

    def test_decide_rules_and_identifiability_classes(self):
        def node(pass_, people=60):
            return {"people_both_days": people, "rho_react_perm_p": 0.001 if pass_ else 0.5,
                    "rho_react_ci95": [0.2, 0.6] if pass_ else [-0.1, 0.3]}
        a = {"P": {t: node(t in ("rr_mad", "eda_rise")) for t in C18.TARGETS},
             "H2_delta": {"delta_ci95": [0.1, 0.3]}, "C": {t: node(t == "rr_mad") for t in C18.TARGETS}}
        d = C18.decide(a)
        self.assertEqual(d["H1"], "slope_reproducible:rr_mad,eda_rise")
        self.assertEqual(d["H2"], "levels_more_persistent")
        self.assertEqual(d["H3"], {"rr_mad": "reactivity_not_explained_by_channel_gain",
                                   "eda_rise": "reactivity_or_gain_not_separable"})
        self.assertEqual(d["H4"], "conclusion_pathway_dependent:eda_rise")
        a["P"]["rr_mad"]["people_both_days"] = 10  # A2: one short target is not evaluable; the rest still count
        d2 = C18.decide(a)
        self.assertEqual(d2["H1"], "slope_reproducible:eda_rise")
        self.assertIn("rr_mad", d2["h1_not_evaluable"])
        for t_ in C18.TARGETS:
            a["P"][t_]["people_both_days"] = 10
        self.assertEqual(C18.decide(a)["H1"], "insufficient")

    def test_shared_theme_sensitivity_drops_only_shared_themes(self):
        f = world(n=40, seed=8)
        f["theme"] = np.where(f.video.str[1:].astype(int) % 2 == 0, "even", "odd")
        f.loc[(f.day == 2) & (f.theme == "odd"), "theme"] = "odd2"  # 'odd' appears on Day 1 only
        A = C18.stimulus_property(f, "rating_arousal", 7)
        arrays = C18.session_arrays(f, A, "rr_mad", 1.0)
        kept = C18.without_shared_themes(arrays, C18.theme_sets(f))
        for (_, day, _, _, _, th), (_, _, _, _, _, th2) in zip(arrays, kept):
            self.assertTrue(set(th2) <= ({"odd"} if day == 1 else {"odd2"}))  # 'even' is on both days
            self.assertLess(len(th2), len(th))

    def test_h4_ignores_targets_not_evaluable_in_curated(self):
        def node(pass_, people=60):
            return {"people_both_days": people, "rho_react_perm_p": 0.001 if pass_ else 0.5,
                    "rho_react_ci95": [0.2, 0.6] if pass_ else [-0.1, 0.3]}
        a = {"P": {t: node(t == "rr_mad") for t in C18.TARGETS}, "H2_delta": {"delta_ci95": [None, None]},
             "C": {t: node(False, people=10 if t == "rr_mad" else 60) for t in C18.TARGETS}}
        self.assertEqual(C18.decide(a)["H4"], "conclusion_pathway_robust")
        a["C"] = None
        self.assertEqual(C18.decide(a)["H4"], "insufficient_no_curated")

    def test_standardized_slope_is_gain_free(self):
        # A2: the gain-only world reproduces raw slopes, but not standardized slopes
        f = world(react_sd=0.0, gain_sd=0.5, seed=6)
        A = C18.stimulus_property(f, "rating_arousal", 7)
        P = C18.Paired(C18.table_from(C18.session_arrays(f, A, "rr_mad", 1.0)))
        st = P.stats()
        self.assertGreater(st["react"], 0.6)
        self.assertLess(abs(st["react_std"]), 0.3)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=40)
        shutil.copytree(root / "release" / "PREPROCESSED", root / "release" / "CURATED")
        old = (C18.BOOT, C18.PERM, C18.SHUFFLES)
        C18.BOOT, C18.PERM, C18.SHUFFLES = 100, 100, 5  # code path only; spawned stages use the frozen values
        try:
            cls.receipt = C18.run(root / "release", root / "out", mounted=False, workers=2)
        finally:
            C18.BOOT, C18.PERM, C18.SHUFFLES = old
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", (r.get("stages"), r.get("job_status")))
        a = r["E18"]["analysis"]
        self.assertEqual(set(a["P"]), set(C18.TARGETS))
        for t in C18.TARGETS:  # identical pathways must agree exactly
            if a["P"][t]["rho_react"] is not None:
                self.assertEqual(a["P"][t]["rho_react"], a["C"][t]["rho_react"], t)
        self.assertNotIn("participant_id", (self.out / C18.REPORT).read_text(encoding="utf-8"))

    def test_scorer_rederives_labels_and_refuses_tampering(self):
        d = S18.score(self.receipt, allow_fixture=True)
        if self.receipt["E18"]["decisions"]["H1"] == "insufficient":
            self.assertIn("H1:insufficient_is_not_a_scored_outcome", d["problems"])
        else:
            self.assertEqual(d["status"], "scored", d)
        bad = json.loads(json.dumps(self.receipt))
        bad["E18"]["decisions"]["H2"] = "made_up"
        self.assertIn("H2:stored_label_mismatch", S18.score(bad, allow_fixture=True)["problems"])


class E18RecordTests(unittest.TestCase):
    """The registry claim and capability entry are derived from the decision, and refuse an unexpected one."""

    @staticmethod
    def _synthetic(passing=("clean_2_2_relative", "rr_mad")):
        P = {}
        for i, t in enumerate(C18.TARGETS):
            ok = t in passing
            P[t] = {"rho_react_ci95": [0.1, 0.5] if ok else [-0.2, 0.3 if i % 2 else 0.5], "h1_pass": ok,
                    "population_reactivity_ci95": [0.001, 0.01] if i < 3 else [-0.01, 0.01],
                    "rho_react": 0.3 if ok else 0.0}
        r = {"E18": {"analysis": {"P": P, "H2_delta": {"delta": 0.39, "delta_ci95": [0.30, 0.51]},
                                  "cross_pathway": {t: {"r_slope_P_vs_C": 0.99} for t in C18.TARGETS},
                                  "trials": 100, "recorded_ids": 10},
                     "decisions": {"h1_passing": list(passing)}}, "device": "cpu"}
        d = {"primary": {"label": "slope_reproducible:" + ",".join(passing)},  # real DECISION_E18 schema
             "H2": "levels_more_persistent", "H3": {}, "H4": "conclusion_pathway_robust",
             "status": "scored", "eye_free_gate": "pass"}
        return r, d

    def test_claim_wording_is_derived_from_the_decision(self):
        from physiotrust.tools import build_evidence as BE
        r, d = self._synthetic()
        c = BE._reactivity(r, d, {"file": "s"}, {"file": "d"})
        n = len(C18.TARGETS)
        self.assertEqual(c["id"], "HABS-E18-INDIVIDUAL-REACTIVITY")
        self.assertIn(f"population level for 3 targets", c["wording"])
        self.assertIn(f"{n - 2} of {n} targets fail", c["wording"])
        excl = sum(1 for t in C18.TARGETS if r["E18"]["analysis"]["P"][t]["rho_react_ci95"][1] < 0.35)
        self.assertIn(f"0.35 or more is excluded for {excl}", c["wording"])
        self.assertTrue(c["reading"].startswith("author's post hoc reading"))
        self.assertNotIn("not a reproducible response", c["wording"])

    def test_claim_refuses_a_different_set_of_passes(self):
        from physiotrust.tools import build_evidence as BE
        r, d = self._synthetic(passing=("rr_mad",))
        with self.assertRaises(SystemExit):
            BE._reactivity(r, d, {"file": "s"}, {"file": "d"})
        r, d = self._synthetic()
        r["E18"]["analysis"]["P"]["rr_mad"]["h1_pass"] = False  # stored decision disagrees with the flags
        with self.assertRaises(SystemExit):
            BE._reactivity(r, d, {"file": "s"}, {"file": "d"})

    def test_capability_entry_requires_a_scored_eye_free_decision(self):
        from physiotrust.tools import capability_matrix as CM
        _, d = self._synthetic()
        cap = CM.reactivity({"rule": "base"}, d)["individual_reactivity"]
        self.assertEqual(cap["slope_test"], d["primary"]["label"])
        self.assertEqual(cap["evidence"], ["HABS-E18-INDIVIDUAL-REACTIVITY"])
        for bad in ({"status": "fixture"}, {"eye_free_gate": "fail"}):
            with self.assertRaises(SystemExit):
                CM.reactivity({"rule": "base"}, d | bad)


if __name__ == "__main__":
    unittest.main()
