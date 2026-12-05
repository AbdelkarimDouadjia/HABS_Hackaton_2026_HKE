"""E27C end-to-end on the synthetic raw release with REALISTIC clips (10.25 s, as the outcome-blind audit found),
plus adversarial checks of the strict scorer (complete-bundle binding, Boolean substitution, support arithmetic,
frozen margin and draws, structural insufficient support)."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from physiotrust import campaign_e27c as C
from physiotrust import synthetic_raw as SR
from physiotrust.verify import score_e27c as S

HERE = Path(C.__file__).resolve().parent
PIN = hashlib.sha256((HERE / "FREEZE_E27C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class EndToEndE27C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        with mock.patch.object(SR, "CLIP_S", 10.25):
            SR.write_release(root / "release", n_people=70, seed=71, clips=22, n_videos=24)
        cls.out = root / "out"
        cls.receipt = C.run(root / "release", cls.out, mounted=False, workers=2)
        cls.man = C.code_manifest()
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _score(self, obj=None, *, drop=None, extra_listing=False, stale_sums=False):
        if obj is None and drop is None and not extra_listing:
            return S.score(self.out, allow_fixture=True, expected_manifest=self.man, pinned_protocol=PIN)
        type(self).n += 1
        b = Path(self.tmp.name) / f"b{self.n}"
        shutil.copytree(self.out, b)
        if obj is not None:
            (b / C.REPORT).write_text(json.dumps(obj), encoding="utf-8")
        if not stale_sums:
            names = list(C.BUNDLE) + (["extra.json"] if extra_listing else [])
            if extra_listing:
                (b / "extra.json").write_text("{}", encoding="utf-8")
            (b / C.SUMS).write_text("".join(f"{hashlib.sha256((b / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in names), encoding="utf-8")
        if drop:
            (b / drop).unlink()
        return S.score(b, allow_fixture=True, expected_manifest=self.man, pinned_protocol=PIN)

    def _obj(self):
        return json.loads((self.out / C.REPORT).read_text(encoding="utf-8"))

    def test_completes_realistic_windows_eye_free_aggregate_only_and_scores(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        a = r["E27C"]["analysis"]
        self.assertEqual(a["status"], "computed")
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertTrue(r["extraction"]["complete"])
        sup = a["support"]
        self.assertGreater(sup["share_rows_window_ge_temporal_min"], .9)          # 10.25-s clips -> D = 10 s
        self.assertGreater(sup["row_temporal_complete_share"], .5)
        self.assertFalse(a["insufficient_temporal_support"], sup)
        self.assertEqual(set(a["populations"]), {"full", "u"})
        self.assertEqual(r["device"], "cpu")
        txt = (self.out / C.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", txt)
        self.assertNotIn("P90", txt)
        out = self._score()
        self.assertEqual(out["status"], "scored", out["problems"])
        self.assertEqual(out["decision_class"], "scientific")

    def test_forged_label_and_fake_mount_refused(self):
        o = self._obj()
        o["E27C"]["decisions"]["label_temporal"] = "temporal_order_gain_supported" \
            if o["E27C"]["decisions"]["label_temporal"] != "temporal_order_gain_supported" else "temporal_order_inconclusive"
        self.assertIn("stored_label_temporal_differs_from_rederived", self._score(o)["problems"])
        o = self._obj()
        o["mode"] = "organizer_mount"
        self.assertIn("missing_external_trusted_provenance", self._score(o)["problems"])

    def test_contrast_draws_margin_and_boolean_substitution_detected(self):
        o = self._obj()
        o["E27C"]["analysis"]["populations"]["u"]["contrasts"]["P_vs_O:acc"]["mean"] += 0.03
        self.assertIn("contrast_not_arm_difference:u:P_vs_O:acc", self._score(o)["problems"])
        o = self._obj()
        o["E27C"]["analysis"]["populations"]["full"]["contrasts"]["P_vs_T:acc"]["valid_draws"] = 999
        self.assertIn("contrast_draws_not_frozen:full:P_vs_T:acc", self._score(o)["problems"])
        o = self._obj()
        o["E27C"]["analysis"]["frozen"]["margin"] = 0.02
        self.assertIn("frozen_margin_differs", self._score(o)["problems"])
        o = self._obj()
        o["E27C"]["analysis"]["populations"]["full"]["design"]["untied_pairs"] = True
        self.assertIn("impossible_pair_counts:full", self._score(o)["problems"])
        o = self._obj()
        o["extraction"]["eye_access_violations"] = False
        self.assertIn("eye_access_violations_not_exact_zero", self._score(o)["problems"])
        o = self._obj()
        o["E27C"]["analysis"]["support"]["candidate_pairs"] = True
        self.assertIn("support_malformed", self._score(o)["problems"])
        o = self._obj()
        o["extraction"]["complete"] = 1
        self.assertIn("extraction_not_complete", self._score(o)["problems"])

    def test_support_arithmetic_and_gate_rederived(self):
        o = self._obj()
        o["E27C"]["analysis"]["support"]["pair_share"] = 0.99
        self.assertIn("support_pair_share_not_arithmetic", self._score(o)["problems"])
        o = self._obj()
        o["E27C"]["analysis"]["support"]["gate_passed"] = False
        p = self._score(o)["problems"]
        self.assertIn("support_gate_not_rederived", p)
        o = self._obj()
        o["E27C"]["analysis"]["support"]["gate"]["pair_share_min"] = 0.1
        self.assertIn("support_gate_thresholds_not_frozen", self._score(o)["problems"])

    def test_complete_bundle_binding(self):
        self.assertIn("missing_mandatory_artifact:PHYSIOTRUST_E27C_COVERAGE.json",
                      self._score(self._obj(), drop=C.COVERAGE)["problems"])
        self.assertIn("bundle_listing_not_exact", self._score(self._obj(), extra_listing=True)["problems"])
        o = self._obj()
        o["elapsed_seconds"] = 1.0
        self.assertIn("artifact_hash_mismatch:physiotrust_e27c_study.json", self._score(o, stale_sums=True)["problems"])

    def test_structural_insufficient_support_is_scored_not_scientific(self):
        o = self._obj()
        a = o["E27C"]["analysis"]
        sup = a["support"]
        sup["usable_temporal_pairs"] = sup["candidate_pairs"] // 10
        sup["pair_share"] = sup["usable_temporal_pairs"] / sup["candidate_pairs"]
        sup["gate_passed"] = False
        a["insufficient_temporal_support"] = True
        for k in ("populations", "donor_accounting", "coefficients", "frozen"):
            a.pop(k, None)
        lab = "insufficient_temporal_support"
        o["E27C"]["decisions"] = {"status": "decided", "label": lab, "label_physiology": lab, "label_temporal": lab}
        out = self._score(o)
        self.assertEqual(out["status"], "scored", out["problems"])
        self.assertEqual(out["decision_class"], "structural_insufficient_support")
        o2 = copy.deepcopy(o)
        o2["E27C"]["decisions"]["label_temporal"] = "temporal_order_gain_excluded"   # cannot claim a negative
        self.assertIn("stored_label_temporal_differs_from_rederived", self._score(o2)["problems"])

    def test_pin_matches_frozen_protocol(self):
        self.assertEqual(S.PINNED_PROTOCOL_LF_SHA256, PIN)


if __name__ == "__main__":
    unittest.main()
