"""E22 end-to-end on the synthetic raw release fixture, plus information-time and control checks."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from physiotrust import campaign_e22 as C22
from physiotrust import e22_calibration as E22
from physiotrust import score_e22 as S22
from physiotrust.synthetic_raw import write_release


class EndToEndE22(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=12, seed=71)
        cls.receipt = C22.run(root / "release", root / "out", mounted=False, workers=2, n_surrogates=19)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completes_scores_and_refuses_fixture_in_mounted_mode(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        a = r["E22"]["analysis"]
        self.assertIn("T1C_minus_T0C", a["primary_person_disjoint_5fold"]["contrasts"])
        self.assertNotIn("participant_id", (self.out / C22.REPORT).read_text(encoding="utf-8"))
        self.assertEqual(S22.score(r, allow_fixture=True)["status"], "scored")
        self.assertEqual(S22.score(r)["status"], "refused")
        bad = json.loads(json.dumps(r))
        bad["E22"]["decisions"]["primary_e22_status"] = "physiology_adds_beyond_calibration"
        if r["E22"]["decisions"]["primary_e22_status"] != "physiology_adds_beyond_calibration":
            self.assertIn("primary_e22_status:stored_label_mismatch", S22.score(bad, allow_fixture=True)["problems"])


class InformationTime(unittest.TestCase):
    def _trials(self, seed=0, people=40, per=20):
        rng = np.random.default_rng(seed)
        out = []
        for p in range(people):
            bias = rng.normal(0, 1.5)
            for k in range(per):
                v = f"v{rng.integers(0, 30)}"
                out.append({"participant_id": f"P{p:03d}", "video": v, "theme": f"t{int(v[1:]) % 6}", "day": 1,
                            "order": k + 1, "exposure": 1, "duration": 30.0, "gfp_segments": [np.zeros(3)],
                            "rating_arousal": float(np.clip(np.round(5 + bias + rng.normal(0, 1)), 1, 9))})
        return out

    def test_own_later_ratings_do_not_move_own_offsets(self):
        t = self._trials()
        f = E22.frame(t)
        base = E22.predictions(f)
        g = f.copy()
        g.loc[(g.fold == 0) & (g.pos >= E22.QUERY_FROM), "r"] += 3.0
        pert = E22.predictions(g)
        b, q = base[base.fold == 0], pert[pert.fold == 0]
        self.assertTrue(np.allclose(b["off"].to_numpy(), q["off"].to_numpy()))
        self.assertTrue(np.allclose(b["CAL5"].to_numpy(), q["CAL5"].to_numpy()))

    def test_calibration_recovers_person_offsets_and_wrong_person_does_not(self):
        r = E22.evaluate_e22(self._trials(seed=3, people=60), n_boot=50)
        cal = r["primary_person_disjoint_5fold"]["arm_mean_concordance"]["CAL5"]
        wrong = r["negative_control_wrong_person"]["wrong_person_cal5_mean_over_shifts"]
        self.assertGreater(cal, 0.6)
        self.assertLess(abs(wrong - 0.5), 0.05)


if __name__ == "__main__":
    unittest.main()
