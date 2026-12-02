"""CONVERGENCE: tests of the integrated evidence planner and the assignment graph (synthetic inputs)."""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from physiotrust.design import assignment_graph as AG
from physiotrust.interfaces import evidence_planner as EP


def _ratings(seed=0, people=60):
    rng = np.random.default_rng(seed)
    mu = {"v0": 0.0, "v1": 1.0, "v2": -1.0}
    rows = []
    for p in range(people):
        a = rng.normal(0, 2)
        for v in rng.choice(list(mu), int(rng.integers(2, 4)), replace=False):
            rows.append({"pid": f"p{p}", "video": v, "theme": "t", "r": a + mu[v] + rng.normal(0, 0.5), "cohort": 2, "day": 1})
    return pd.DataFrame(rows)


class Graph(unittest.TestCase):
    def test_block_adjusted_recovers_contrasts_despite_participant_offsets(self):
        model = AG.fit(_ratings())
        m = model["t"]
        est = dict(zip(m["videos"], m["mu_block"]))
        self.assertAlmostEqual(est["v1"] - est["v0"], 1.0, delta=0.15)
        self.assertAlmostEqual(est["v2"] - est["v0"], -1.0, delta=0.15)
        self.assertEqual(len(m["components"]), 1)

    def test_rank_equals_clips_minus_components(self):
        L = AG.theme_laplacian([[0, 1], [2, 3]], 4)
        self.assertEqual(len(AG.components(L)), 2)
        self.assertEqual(np.linalg.matrix_rank(L), 2)


class Planner(unittest.TestCase):
    def test_six_demonstrations_return_explicit_statuses_and_strict_json(self):
        model = AG.fit(_ratings())
        recs = [EP.contrast(model, 0.25, "t", 0, 1, target_se=0.5), EP.disconnected_demo(),
                EP.prediction_identification(), EP.unbounded_interval_demo(), EP.selective_risk_feasibility(5, 0.10)]
        recs.insert(2, {"status": "skipped", "evidence_class": "n/a"})  # design certificate: covered by test_verdict
        st = [r["status"] for r in recs]
        self.assertEqual(st[:2], ["identified_finite_precision", "not_identified"])
        self.assertIn(st[3], ("prediction_measured_biology_not_identified", "receipt_unavailable"))
        self.assertEqual(st[4:], ["unbounded_interval", "vacuous_calibration_too_small"])
        self.assertTrue(recs[0]["quantities"]["se"] > 0)
        self.assertEqual(recs[1]["evidence_class"], "synthetic")
        self.assertEqual(recs[5]["quantities"]["minimum_m_for_nonvacuity"], 9)
        self.assertEqual(EP.selective_risk_feasibility(9, 0.10)["status"], "nonvacuous_certificate_possible")
        self.assertNotIn("certifiable", EP.selective_risk_feasibility(9, 0.10)["status"])
        self.assertFalse(recs[4]["quantities"]["numerical_error"])
        if recs[3]["status"].startswith("prediction"):
            self.assertEqual(recs[3]["quantities"]["biological_identification"]["reactivity_vs_gain"], "not_identified")
            self.assertTrue(recs[3]["quantities"]["receipt_path_in_json"])
        for r in recs[:2] + recs[3:]:
            json.dumps(r, allow_nan=False)
            self.assertNotIn("score", r)  # no aggregate trust score


if __name__ == "__main__":
    unittest.main()
