"""Tests for the M15-M17 cross-visit rest mechanism arms (CROSS_DAY_REST_FREEZE.md)."""
from __future__ import annotations

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from . import cross_day_rest as cdr, robust_rest_eb, session_study as study
from .runner import protocol
from .session_models import protocol as sp
from .test_pipeline import synthetic


def fixture(day1_rest="same", seed=7):
    """Synthetic sessions whose rest features carry each person's offset (i/10) plus small day-level noise."""
    f = synthetic()
    rng = np.random.default_rng(seed)
    person = f.participant_id.str.split("-").str[-1].astype(float) / 10
    f["rest_amplitude"] = person
    perm = {p: q for p, q in zip(sorted(f.participant_id.unique()), rng.permutation(sorted(f.participant_id.unique())))}
    for col in robust_rest_eb.REST_FEATURE_COLS:
        noise = {(p, d): rng.normal(0, .01) for p, d in f[["participant_id", "day"]].drop_duplicates().itertuples(index=False)}
        f[col] = person + [noise[(p, d)] for p, d in zip(f.participant_id, f.day)]
        if day1_rest == "other_person":  # Day-1 rest taken from a different person: cross-visit trait information destroyed
            donor = f.participant_id.map(perm).str.split("-").str[-1].astype(float) / 10
            f.loc[f.day.eq(1), col] = donor[f.day.eq(1)]
        elif day1_rest == "same":  # Day-1 rest identical to Day-2 rest: previous-visit input == same-session input
            day2 = f[f.day.eq(2)].groupby("participant_id")[col].first()
            f.loc[f.day.eq(1), col] = f.loc[f.day.eq(1), "participant_id"].map(day2)
    return f


def run(frame, design="held_id"):
    cfg = protocol() | sp()
    with threadpool_limits(limits=1):
        return study.evaluate(frame, cfg, "pre_video", design, False)


class CrossDayRestChecks(unittest.TestCase):
    def test_helpers_chronology_and_donors(self):
        table = {("a", 1.0): {c: 1.0 for c in robust_rest_eb.REST_FEATURE_COLS},
                 ("a", 2.0): {c: 2.0 for c in robust_rest_eb.REST_FEATURE_COLS},
                 ("a", 3.0): {c: 3.0 for c in robust_rest_eb.REST_FEATURE_COLS},
                 ("b", 2.0): {c: 5.0 for c in robust_rest_eb.REST_FEATURE_COLS},
                 ("c", 2.0): {c: np.nan for c in robust_rest_eb.REST_FEATURE_COLS}}
        self.assertIsNone(cdr.previous_visit(table, "a", 1.0))  # no earlier day: never the same or a later day
        self.assertEqual(cdr.previous_visit(table, "a", 3.0)["rest_rr_mad"], 2.0)  # most recent earlier day
        self.assertIsNone(cdr.previous_visit(table, "b", 2.0))
        donors = cdr.donor_map(table, 301126)
        self.assertNotIn(("c", 2.0), donors)  # incomplete rest never donates or receives
        self.assertTrue(all(k[0] != v[0] for k, v in donors.items()))  # always a different participant
        self.assertEqual(donors, cdr.donor_map(dict(reversed(list(table.items()))), 301126))  # order-invariant

    def test_identical_rest_across_days_reproduces_m13_and_no_rest_is_m11(self):
        r = run(fixture("same"))
        fits = r["fits"]
        self.assertTrue(all(f.get("m15_prior_visit_sessions", 0) > 0 for f in fits))
        for b in ("0", "1", "3", "5", "10"):
            node = r["budgets"][b]["cross_day"]
            self.assertEqual(node["status"], "scored")
            self.assertAlmostEqual(node["mae"]["M15"], node["mae"]["M13"], places=12)
            self.assertIn("M17-M15", node["comparisons"])
        b0 = r["budgets"]["0"]["cross_day"]
        self.assertAlmostEqual(b0["mae"]["M17"], b0["mae"]["M11"], places=12)  # no rest + no support = population model
        self.assertLess(b0["mae"]["M13"], b0["mae"]["M17"])  # rest carries the person offset in this fixture
        self.assertGreater(b0["mae"]["M16"], b0["mae"]["M13"])  # another person's rest does not
        for b in ("0", "5"):
            self.assertIn("id_clip", r["budgets"][b]["cross_day"]["comparisons"]["M17-M15"])
            self.assertEqual(set(r["budgets"][b]["cross_day_domains"]), {"levels", "no_eye", "EEG", "ECG", "Respiration"})
        self.assertNotIn("cross_day_domains", r["budgets"]["3"])

    def test_other_person_day1_rest_loses_the_previous_visit_benefit(self):
        same, other = run(fixture("same")), run(fixture("other_person"))
        b_same, b_other = same["budgets"]["0"]["cross_day"]["mae"], other["budgets"]["0"]["cross_day"]["mae"]
        self.assertAlmostEqual(b_same["M13"], b_other["M13"], places=12)  # same-session input unchanged
        self.assertGreater(b_other["M15"], b_same["M15"] + 1e-6)

    def test_all_days_design_only_later_days_are_cross_day(self):
        r = run(fixture("same"), "all_days_held_id")
        node, overall = r["budgets"]["5"]["cross_day"], r["budgets"]["5"]["overall"]
        self.assertEqual(node["status"], "scored")
        self.assertLess(node["queries"], overall["queries"])  # Day-1 queries have no earlier visit
        self.assertLessEqual(node["sessions"], overall["sessions"] / 2 + 1e-9)


if __name__ == "__main__":
    unittest.main()
