"""Synthetic tests for Campaign E10 (reliability under synthetic degradation of calibration inputs) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import copy
import hashlib
import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e10 as C10
from physiotrust import engine as E
from physiotrust import score_e10 as S10
from physiotrust.method import calibration as cal
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


def _frame(n_people=3):
    rows = []
    for p in range(n_people):
        for order in range(1, 21):
            row = {"participant_id": f"x{p}", "day": 2, "order": order, "cohort": "2", "exposure": 1,
                   "video": f"v{order}", "start_s": order * 10.0, "end_s": order * 10.0 + 5}
            row.update({t: float(order + p) for t in E.TARGETS})
            row.update({rc: 1.0 for rc in ("rest_resp_log_amplitude", "rest_amplitude", "rest_rr_mad", "rest_eda_std",
                                            "rest_clean_0_1_relative", "rest_clean_1_3_relative", "rest_clean_2_2_relative")})
            rows.append(row)
    return pd.DataFrame(rows)


class Perturbations(unittest.TestCase):
    def setUp(self):
        self.f = _frame()
        self.scale = np.full(len(E.TARGETS), 2.0)

    def test_queries_never_change(self):
        late = self.f.order.gt(C10.EARLY)
        for s in C10.SCENARIOS:
            p = C10.perturb(self.f, s, self.scale)
            pd.testing.assert_frame_equal(p.loc[late, E.TARGETS], self.f.loc[late, E.TARGETS], check_dtype=False)

    def test_natural_is_identity(self):
        pd.testing.assert_frame_equal(C10.perturb(self.f, "NATURAL", self.scale), self.f)

    def test_noise_is_deterministic_scaled_and_early_only(self):
        a = C10.perturb(self.f, "NOISE_ALL", self.scale)
        b = C10.perturb(self.f, "NOISE_ALL", self.scale)
        pd.testing.assert_frame_equal(a, b)
        early = self.f.order.le(C10.EARLY)
        d = (a.loc[early, E.TARGETS] - self.f.loc[early, E.TARGETS]).to_numpy()
        self.assertTrue((d != 0).all())
        self.assertAlmostEqual(float(np.std(d) / 2.0), 1.0, delta=0.25)

    def test_noise_ecg_touches_only_ecg(self):
        a = C10.perturb(self.f, "NOISE_ECG", self.scale)
        other = [t for t in E.TARGETS if t not in cal.TARGETS["ECG"]]
        pd.testing.assert_frame_equal(a[other], self.f[other], check_dtype=False)

    def test_resp_gain_shifts_support_and_both_rest_columns_by_log2(self):
        a = C10.perturb(self.f, "RESP_GAIN", self.scale)
        early = self.f.order.le(C10.EARLY)
        np.testing.assert_allclose(a.loc[early, "resp_log_amplitude"] - self.f.loc[early, "resp_log_amplitude"], np.log(2))
        for rc in ("rest_resp_log_amplitude", "rest_amplitude"):
            np.testing.assert_allclose(a[rc] - self.f[rc], np.log(2))

    def test_drop_resp_reaches_the_rest_prior_fallback(self):
        from physiotrust.method import robust_rest_eb as rr
        a = C10.perturb(self.f, "DROP_RESP", self.scale)
        self.assertTrue(a["rest_resp_log_amplitude"].isna().all() and a["rest_amplitude"].isna().all())
        self.assertTrue(np.isnan(rr.rest_value_from(a, "rest_resp_log_amplitude")))
        self.assertFalse(np.isnan(rr.rest_value_from(self.f, "rest_resp_log_amplitude")))

    def test_drop_removes_modality_support_and_rest(self):
        a = C10.perturb(self.f, "DROP_EDA", self.scale)
        early = self.f.order.le(C10.EARLY)
        self.assertTrue(a.loc[early, list(cal.TARGETS["EDA"])].isna().all().all())
        self.assertTrue(a["rest_eda_std"].isna().all())
        self.assertFalse(a.loc[early, list(cal.TARGETS["ECG"])].isna().any().any())

    def test_labels(self):
        pos, mid = {"mean": 0.5, "id_ci95": [0.1, 0.9]}, {"mean": 0.0, "id_ci95": [-0.01, 0.01]}
        self.assertEqual(C10.label_h1(0.9, 0.8, pos), "personal_intervals_adapt_to_noisy_calibration")
        self.assertEqual(C10.label_h1(0.9, 0.88, pos), "not_resolved")  # one-size intervals did not fail
        self.assertEqual(C10.label_h1(0.97, 0.8, pos), "personal_intervals_over_wide")
        self.assertEqual(C10.label_h1(0.8, 0.7, pos), "personal_intervals_under_cover")
        self.assertEqual(C10.label_h1(0.9, 0.8, mid), "not_resolved")
        for args in ((0.9, 0.8, pos), (0.9, 0.88, pos), (0.97, 0.8, pos), (0.8, 0.7, pos), (0.9, 0.8, mid)):
            self.assertEqual(S10._h1(*args), C10.label_h1(*args))
        self.assertEqual(C10.label_calibrated(0.76, 0.86), "calibrated")
        self.assertEqual(C10.label_calibrated(0.74, 0.86), "under_covers")

    def test_scorer_pins_the_protocol(self):
        raw = (Path(C10.__file__).parent / "FREEZE_E10.md").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), S10.PINNED_PROTOCOL_SHA256)

    def test_manifest(self):
        m = C10.code_manifest()
        self.assertIn("FREEZE_E10.md", m["files"])
        self.assertIn("campaign_e10.py", m["files"])


class FixtureRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pt-e10-")
        root = Path(cls.tmp.name)
        write_release(root / "release")
        cls.receipt = C10.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completed_and_aggregate_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        e = r["E10"]
        self.assertEqual(set(e["scenarios"]), set(C10.SCENARIOS))
        self.assertEqual(len({v["queries"] for v in e["scenarios"].values()}), 1)
        for f in self.out.iterdir():
            self.assertIsNone(re.search(r"\bP[0-9]+\b", f.read_text(encoding="utf-8")), f.name)

    def test_natural_detection_baseline_and_noise_inflates_scores(self):
        s = self.receipt["E10"]["scenarios"]
        self.assertNotIn("detection_vs_natural", s["NATURAL"])
        det = s["NOISE_ALL"]["detection_vs_natural"]["personal_score"]
        self.assertGreater(det["mean"], 0)  # noisier calibration clips widen the session's own scale
        drop = s["DROP_EDA"]["detection_vs_natural"]["missing_support_count"]
        self.assertGreaterEqual(drop["mean"], 0)

    def test_scorer(self):
        d = S10.score(self.receipt, allow_fixture=True)
        self.assertEqual(d["status"], "scored", d)
        self.assertEqual(S10.score(self.receipt)["status"], "refused")
        bad = copy.deepcopy(self.receipt)
        lab = bad["E10"]["decisions"]["H1_noise_all"]["label"]
        bad["E10"]["decisions"]["H1_noise_all"]["label"] = "not_resolved" if lab != "not_resolved" else "personal_intervals_under_cover"
        self.assertIn("H1:stored_label_mismatch", S10.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        del bad["E10"]["scenarios"]["DROP_EEG"]
        self.assertIn("scenarios_not_the_frozen_set", S10.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["protocol_sha256"] = "0" * 64
        self.assertIn("provenance_mismatch:protocol_sha256", S10.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["E10"]["scenarios"]["DROP_EDA"] = "not a node"
        self.assertIn("DROP_EDA:not_an_object", S10.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        del bad["E10"]["scenarios"]["RESP_GAIN"]["modality_coverage_personal"]["90"]["Respiration"]
        self.assertEqual(S10.score(bad, allow_fixture=True)["status"], "refused")
        bad = copy.deepcopy(self.receipt)
        bad["extraction"]["eye_access_violations"] = 2
        self.assertIn("eye_access_violations_not_zero", S10.score(bad, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
