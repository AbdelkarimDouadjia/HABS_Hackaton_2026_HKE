"""Adversarial tests for the strict E22 successor verifier (fixture receipts + the real mounted receipt if present)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from physiotrust import campaign_e22 as C22
from physiotrust.synthetic_raw import write_release
from physiotrust.verify import e22_strict as V

REAL = Path("F:/HABS_Competition_Sprint_2026/RESEARCH_EVIDENCE/physiotrust/e22/"
            "da8d0280-636f-43ef-a776-53857c6d7941--20261205T021920-d83571")
DISPATCHED = "3fbf5cd42847822ceab37ae8cf213867bb4d8138"


class StrictVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=12, seed=71)
        C22.run(root / "release", root / "out", mounted=False, workers=2, n_surrogates=19)
        cls.path = root / "out" / C22.REPORT
        cls.text = cls.path.read_text(encoding="utf-8")
        cls.obj = json.loads(cls.text)
        cls.man = C22.code_manifest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _v(self, text: str | None = None, obj: dict | None = None):
        p = Path(self.tmp.name) / "mut.json"
        p.write_text(text if text is not None else json.dumps(obj), encoding="utf-8")
        return V.verify(p, allow_fixture=True, expected_manifest=self.man)

    def _mut(self, fn):
        o = json.loads(self.text)
        fn(o)
        return self._v(obj=o)

    def test_clean_fixture_verifies(self):
        out = self._v(text=self.text)
        self.assertEqual(out["status"], "verified", out["problems"])

    def test_duplicate_keys_refused(self):
        bad = self.text.replace('"job_status": "completed"', '"job_status": "completed", "job_status": "completed"', 1)
        self.assertNotEqual(bad, self.text)
        self.assertEqual(self._v(text=bad)["status"], "refused")

    def test_nan_and_overflow_refused(self):
        a = self.obj["E22"]["analysis"]["primary_person_disjoint_5fold"]["arm_mean_concordance"]
        k = next(iter(a))
        o = json.loads(self.text)
        o["E22"]["analysis"]["primary_person_disjoint_5fold"]["arm_mean_concordance"][k] = "__X__"
        s = json.dumps(o)
        self.assertEqual(self._v(text=s.replace('"__X__"', "NaN"))["status"], "refused")
        self.assertEqual(self._v(text=s.replace('"__X__"', "1e999"))["status"], "refused")

    def test_bool_as_int_rejected(self):
        out = self._mut(lambda o: o["extraction"].__setitem__("eye_access_violations", False))
        self.assertIn("eye_access_violations_not_exact_zero", out["problems"])

    def test_missing_field(self):
        out = self._mut(lambda o: o["E22"]["analysis"].pop("query_rows"))
        self.assertIn("population_count_malformed", out["problems"])

    def test_malformed_ci(self):
        def f(o):
            n = o["E22"]["analysis"]["primary_person_disjoint_5fold"]["contrasts"]["T1C_minus_T0C"]
            n["ci95"] = [n["ci95"][1] + 0.1, n["ci95"][0]]
        self.assertIn("ci_malformed:T1C_minus_T0C", self._mut(f)["problems"])

    def test_impossible_counts(self):
        def f(o):
            pr = o["E22"]["analysis"]["primary_person_disjoint_5fold"]
            pr["untied_fold_matched_pairs"] = pr["total_same_video_fold_pairs"] + 1
        self.assertIn("impossible_counts:untied_plus_ties_ne_total", self._mut(f)["problems"])

    def test_incorrect_primary_contrast(self):
        def f(o):
            o["E22"]["analysis"]["primary_person_disjoint_5fold"]["contrasts"]["T1C_minus_T0C"]["mean"] += 0.05
        self.assertIn("contrast_mean_not_arm_difference:T1C_minus_T0C", self._mut(f)["problems"])

    def test_forged_decision(self):
        def f(o):
            cur = o["E22"]["decisions"]["primary_e22_status"]
            o["E22"]["decisions"]["primary_e22_status"] = ("inconclusive" if cur != "inconclusive"
                                                          else "physiology_adds_beyond_calibration")
        self.assertIn("stored_label_differs_from_rederived", self._mut(f)["problems"])

    def test_invalid_protocol_binding(self):
        out = self._mut(lambda o: o.__setitem__("protocol_lf_sha256", "0" * 64))
        self.assertIn("receipt_protocol_hash_not_pinned", out["problems"])

    def test_code_binding(self):
        out = self._mut(lambda o: o.__setitem__("code_sha256", "f" * 64))
        self.assertIn("code_sha256_not_bound_to_revision", out["problems"])

    def test_unverified_mounted_provenance(self):
        out = self._mut(lambda o: o.__setitem__("mode", "organizer_mount"))
        self.assertIn("missing_or_invalid_execution_revision", out["problems"])
        self.assertIn("missing_external_trusted_provenance", out["problems"])
        self.assertIn("missing_sha256sums", out["problems"])

    @unittest.skipUnless(REAL.exists(), "mounted E22 evidence not available on this machine")
    def test_real_receipt_bound_to_dispatched_revision(self):
        out = V.verify(REAL / "physiotrust_e22_study.json", sums_path=REAL / "SHA256SUMS.txt", revision=DISPATCHED,
                       provenance_path=REAL / "TRUSTED_PROVENANCE_E22.json"
                       if (REAL / "TRUSTED_PROVENANCE_E22.json").exists() else None)
        code_problems = [p for p in out["problems"] if not p.startswith("provenance:") and "trusted_provenance" not in p]
        self.assertEqual(code_problems, [], out["problems"])
        self.assertEqual(out["derived_label"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
