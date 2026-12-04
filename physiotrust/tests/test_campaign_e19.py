"""Synthetic & integration tests for Campaign E19 (FREEZE_E19.md) and its fail-closed scorer.

Fixtures verify software mechanics, invariants, and schemas only; they carry no empirical HABS weight.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e19 as C19
from physiotrust import score_e19 as S19
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


class UnitsE19(unittest.TestCase):
    def test_hcp_quantile_m8_vs_m9_and_inf_mass_preservation(self):
        bags_8 = [[float(k)] for k in range(1, 9)]
        r8 = C19.hcp_quantile(bags_8, alpha=0.10)
        self.assertTrue(r8["is_infinite"])
        self.assertEqual(r8["effective_groups"], 8)

        bags_9 = [[float(k)] for k in range(1, 10)]
        r9 = C19.hcp_quantile(bags_9, alpha=0.10)
        self.assertFalse(r9["is_infinite"])
        self.assertEqual(r9["q"], 9.0)

        # Preserve valid +inf mass separately from NaN missingness
        bags_heavy_inf = [[float(k)] for k in range(1, 8)] + [[math.inf], [math.inf], [math.nan, math.nan]]
        rh = C19.hcp_quantile(bags_heavy_inf, alpha=0.10)
        self.assertTrue(rh["is_infinite"])
        self.assertEqual(rh["effective_groups"], 9)
        self.assertEqual(rh["empty_groups"], 1)
        self.assertEqual(rh["dropped_nan_scores"], 2)
        self.assertEqual(rh["total_inf_scores"], 2)

    def test_repeated_session_deduplication_prevents_sample_inflation(self):
        # 8 participants x 2 sessions each -> MUST abstain (+inf) when deduplicated by participant_id
        bags_by_pid = {f"P{i}": [0.5 + 0.1 * i] * 6 for i in range(8)}
        res_dedup = C19.session_fraction_quantile(bags_by_pid, epsilon=0.20, delta=0.10)
        self.assertTrue(res_dedup["is_infinite"])
        self.assertEqual(res_dedup["dedup_participants"], 8)

        bags_19 = {f"P{i}": [0.2 + 0.05 * i, 0.3 + 0.05 * i, 0.4 + 0.05 * i, 0.5 + 0.05 * i, 0.6 + 0.05 * i] for i in range(19)}
        res_19 = C19.session_fraction_quantile(bags_19, epsilon=0.20, delta=0.10)
        self.assertFalse(res_19["is_infinite"])
        self.assertEqual(res_19["dedup_participants"], 19)

    def test_causal_stopping_perturbation_invariants(self):
        audit = C19.run_causal_perturbation_audit(seed=20261203)
        self.assertTrue(audit["future_support_invariant"])
        self.assertTrue(audit["future_missingness_invariant"])
        self.assertTrue(audit["future_outcome_invariant"])


class EndToEndE19(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=60, seed=42)
        cls.receipt = C19.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e19_end_to_end_completes_and_scores_cleanly(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        a = r["E19"]["analysis"]
        self.assertTrue(a["stage_a_query_key_parity"])
        for k in ("Stage_A_parity", "Stage_B_hcp", "Stage_C_causal_budget", "Stage_D_session_fraction", "Stage_E_usable_assurance"):
            self.assertIn(k, a)
        text = (self.out / C19.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertTrue((self.out / "SHA256SUMS.txt").exists())

        scored = S19.score(r, allow_fixture=True)
        self.assertEqual(scored["status"], "scored", scored)
        self.assertEqual(S19.score(r)["status"], "refused")

        bad = json.loads(json.dumps(r))
        bad["E19"]["decisions"]["primary_e19_status"] = "fabricated"
        self.assertIn("primary_e19_status:stored_label_mismatch", S19.score(bad, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
