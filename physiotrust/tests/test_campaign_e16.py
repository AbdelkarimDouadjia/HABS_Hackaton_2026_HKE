"""Synthetic tests for Campaign E16 (split-conformal validity and joint coverage) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e16 as C16
from physiotrust import score_e16 as S16
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


class Units(unittest.TestCase):
    def test_conformal_rank_has_finite_sample_coverage(self):
        rng = np.random.default_rng(0)
        for n, alpha in ((19, 0.10), (40, 0.10), (60, 0.20)):
            hits = []
            for _ in range(4000):
                s = rng.exponential(size=n + 1)  # n calibration scores and one test score, exchangeable
                hits.append(s[-1] <= C16.conformal_rank(s[:-1], alpha))
            cov = float(np.mean(hits))
            exact = math.ceil((n + 1) * (1 - alpha)) / (n + 1)  # the theorem's exact value for continuous scores
            self.assertGreaterEqual(cov, 1 - alpha - 0.015, (n, alpha, cov))
            self.assertAlmostEqual(cov, exact, delta=0.015)
        self.assertEqual(C16.conformal_rank(np.arange(5.0), 0.10), np.inf)  # k = 6 > n

    def test_one_per_id_draws_only_finite_queries(self):
        s = [np.array([[1.0, np.nan], [2.0, np.nan]]), np.array([[np.nan, 3.0]])]
        out = C16.one_per_id(s, np.random.default_rng(1))
        self.assertIn(out[0, 0], (1.0, 2.0))
        self.assertTrue(np.isnan(out[0, 1]))
        self.assertEqual(out[1, 1], 3.0)

    def test_max_score_and_joint_coverage(self):
        err = np.array([[0.5, 2.0], [np.nan, 0.1], [np.nan, np.nan]])
        s = C16.max_score(err, np.ones(2), np.array([1.0, 2.0]))
        self.assertEqual(s[0], 1.0)
        self.assertAlmostEqual(s[1], 0.05)
        self.assertTrue(np.isnan(s[2]))
        rec = {"err": {C16.K: np.array([[0.5, 2.0] + [np.nan] * (C16.J - 2), [0.1, 0.1] + [np.nan] * (C16.J - 2)])}}
        row = C16.session_row(rec, np.full(C16.J, 1.0), 0.9)
        self.assertAlmostEqual(row["joint"], 0.5)  # first query misses coordinate 2
        self.assertAlmostEqual(row["cov"], 0.75)

    def test_infinite_threshold_counts_as_covered_and_bonferroni_is_infeasible_at_27_ids(self):
        sub = np.random.default_rng(2).exponential(size=27)
        self.assertTrue(np.isinf(C16.conformal_rank(sub, 0.10 / C16.J)))
        self.assertTrue(np.isfinite(C16.conformal_rank(sub, 0.10)))
        rec = {"err": {C16.K: np.array([[0.5] * C16.J, [3.0] * C16.J])}}
        row = C16.session_row(rec, np.full(C16.J, np.inf), 0.9)
        self.assertEqual(row["cov"], 1.0)
        self.assertEqual(row["joint"], 1.0)
        self.assertEqual(row["inf_share"], 1.0)
        self.assertTrue(np.isnan(row["wid"]))
        scaled = C16.session_row(rec, np.full(C16.J, 1.0), 0.9, units=np.full(C16.J, 2.0))
        self.assertAlmostEqual(scaled["wid"], 4.0)  # width rescaled into common units

    def test_decide_rules(self):
        def node(rel, joint_sub, joint_max, ratio):
            n = {a: {"joint_ci95": [0.5, 0.6]} for a in C16.ARMS}
            n["SPLIT_SUB"]["joint_ci95"] = joint_sub
            n["MAX_SCORE"]["joint_ci95"] = joint_max
            return {"levels": {"90": n | {"isc_rel_change_sub_vs_cf": rel, "width_ratio_max_vs_bonferroni": ratio}},
                    "split": {"bonferroni_infinite_coordinates": {"90": 0}, "split_sub_infinite_coordinates": {"90": 0}}}
        d = C16.decide(node((0.01, [0.0, 0.03]), [0.4, 0.5], [0.88, 0.92], (-0.1, [-0.2, -0.05])))
        self.assertEqual(d, {"H1": "validity_is_cheap", "H2a": "marginal_intervals_not_jointly_valid",
                             "H2b": "joint_target_met", "H2c": "max_score_narrower"})
        d = C16.decide(node((0.1, [0.06, 0.2]), [0.84, 0.9], [0.8, 0.9], (0.1, [0.05, 0.2])))
        self.assertEqual(d["H1"], "validity_is_costly")
        self.assertEqual(d["H2b"], "joint_target_not_met")
        self.assertEqual(d["H2c"], "bonferroni_narrower")
        x = node((0.01, [0.0, 0.03]), [0.4, 0.5], [0.88, 0.92], (None, [None, None]))
        x["split"]["bonferroni_infinite_coordinates"]["90"] = 10
        self.assertEqual(C16.decide(x)["H2c"], "bonferroni_infeasible")
        x["split"]["split_sub_infinite_coordinates"]["90"] = 1
        self.assertEqual(C16.decide(x)["H1"], "split_sub_infinite")


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=60)
        cls.receipt = C16.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", (r.get("stages"), r.get("job_status")))
        a = r["E16"]["analysis"]
        self.assertEqual(set(a["levels"]), {"90", "80"})
        self.assertEqual(set(a["levels"]["90"]) >= set(C16.ARMS), True)
        text = (self.out / C16.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertTrue((self.out / "SHA256SUMS.txt").exists())

    def test_scorer_rederives_labels_and_refuses_tampering(self):
        self.assertEqual(S16.score(self.receipt, allow_fixture=True)["status"], "scored")
        bad = json.loads(json.dumps(self.receipt))
        bad["E16"]["decisions"]["H1"] = "made_up"
        self.assertIn("H1:stored_label_mismatch", S16.score(bad, allow_fixture=True)["problems"])
        self.assertEqual(S16.score(self.receipt)["status"], "refused")


if __name__ == "__main__":
    unittest.main()
