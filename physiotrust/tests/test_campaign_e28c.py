"""E28C end-to-end on the synthetic raw release with realistic 10.25-s clips, plus adversarial checks of the strict
scorer (complete-bundle binding, Boolean substitution, support arithmetic, frozen constants and draws, policy
differences, use accounting, inner support, structural insufficient support)."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from physiotrust import campaign_e28c as C
from physiotrust import e28c_evidence_use as E28
from physiotrust import e28c_synth as S28
from physiotrust import synthetic_raw as SR
from physiotrust.verify import score_e28c as S

HERE = Path(C.__file__).resolve().parent
PIN = hashlib.sha256((HERE / "FREEZE_E28C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class EndToEndE28C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        with mock.patch.object(SR, "CLIP_S", 10.25):
            SR.write_release(root / "release", n_people=80, seed=71, clips=30, n_videos=30)
        cls.out = root / "out"
        cls.receipt = C.run(root / "release", cls.out, mounted=False, workers=2)
        cls.man = C.code_manifest()
        cls.n = 0
        # The small raw fixture has too few differing T/P decisions for the frozen inner-support minimum, so its
        # receipt is structural. The scientific path is exercised by grafting an analysis of the
        # quality-heterogeneous synthetic frame into the same receipt (every other binding unchanged).
        a = E28.evaluate(S28.make("quality_hetero", n_people=60, seed=1), n_boot=200)
        a["stage0"] = cls.receipt["stage0"]
        sci = json.loads((cls.out / C.REPORT).read_text(encoding="utf-8"))
        sci["E28C"] = C._json_safe({"status": "computed", "analysis": a, "decisions": E28.decide(a)})
        cls.sci = sci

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
        return copy.deepcopy(self.sci)

    def test_completes_eye_free_aggregate_only_and_scores(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        a = r["E28C"]["analysis"]
        self.assertEqual(a["status"], "computed")
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertTrue(r["extraction"]["complete"])
        self.assertFalse(a["insufficient_temporal_support"], a["support"])
        self.assertIn("insufficient_inner_support", a)
        self.assertEqual(r["device"], "cpu")
        txt = (self.out / C.REPORT).read_text(encoding="utf-8")
        for forbidden in ("participant_id", "P90", "ch_VALUE_USE", "\"dr\""):
            self.assertNotIn(forbidden, txt)
        self.assertLess(len(txt), 200_000)        # aggregates only
        out = self._score()
        self.assertEqual(out["status"], "scored", out["problems"])
        self.assertEqual(out["decision_class"], "structural_insufficient_support" if a["insufficient_inner_support"]
                         else "scientific")
        out = self._score(self._obj())
        self.assertEqual(out["status"], "scored", out["problems"])
        self.assertEqual(out["decision_class"], "scientific")
        self.assertEqual(out["derived"]["label"], "value_use_gain_supported")
        self.assertIsNone(out["e27c_reproduction"]["matches_e27c_receipt"])   # fixture: not applicable

    def test_forged_label_and_fake_mount_refused(self):
        o = self._obj()
        d = o["E28C"]["decisions"]
        d["label"] = "value_use_gain_supported" if d["label"] != "value_use_gain_supported" else "value_use_inconclusive"
        self.assertIn("stored_label_differs_from_rederived", self._score(o)["problems"])
        o = self._obj()
        o["mode"] = "organizer_mount"
        self.assertIn("missing_external_trusted_provenance", self._score(o)["problems"])

    def test_contrast_constants_accounting_and_boolean_substitution_detected(self):
        a = lambda o: o["E28C"]["analysis"]   # noqa: E731
        full = lambda o: a(o)["populations"]["full"]   # noqa: E731
        o = self._obj()
        full(o)["contrasts"]["VALUE_USE_vs_T_ONLY"]["mean"] += 0.03
        self.assertIn("contrast_not_policy_difference:VALUE_USE_vs_T_ONLY", self._score(o)["problems"])
        o = self._obj()
        full(o)["contrasts"]["VALUE_USE_vs_RANDOM_USE"]["valid_draws"] = 999
        self.assertIn("contrast_draws_not_frozen:VALUE_USE_vs_RANDOM_USE", self._score(o)["problems"])
        for k, v in (("margin", 0.02), ("abstain_cost", 0.3), ("value_ridge", 1.0), ("threshold", 0.01)):
            o = self._obj()
            a(o)["frozen"][k] = v
            self.assertIn(f"frozen_{k}_differs", self._score(o)["problems"])
        o = self._obj()
        full(o)["use_accounting"]["changes_helpful"] = min(1.0, full(o)["use_accounting"]["changes_helpful"] + 0.01)
        self.assertIn("use_accounting_not_arithmetic", self._score(o)["problems"])
        o = self._obj()
        full(o)["design"]["untied_pairs"] = True
        self.assertIn("impossible_pair_counts", self._score(o)["problems"])
        o = self._obj()
        full(o)["policies"].pop("ORACLE_USE")
        self.assertIn("policy_set_not_frozen", self._score(o)["problems"])
        o = self._obj()
        o["extraction"]["eye_access_violations"] = False
        self.assertIn("eye_access_violations_not_exact_zero", self._score(o)["problems"])
        o = self._obj()
        a(o)["support"]["candidate_pairs"] = True
        self.assertIn("support_malformed", self._score(o)["problems"])

    def test_inner_support_rederived(self):
        o = self._obj()
        f0 = next(iter(o["E28C"]["analysis"]["folds"]))
        o["E28C"]["analysis"]["folds"][f0]["inner_diff_rows"] = 5
        p = self._score(o)["problems"]
        self.assertIn(f"fold_support_not_rederived:{f0}", p)
        self.assertIn("inner_support_inconsistent", p)

    def test_support_gate_rederived(self):
        o = self._obj()
        o["E28C"]["analysis"]["support"]["pair_share"] = 0.99
        self.assertIn("support_pair_share_not_arithmetic", self._score(o)["problems"])
        o = self._obj()
        o["E28C"]["analysis"]["support"]["gate_passed"] = False
        self.assertIn("support_gate_not_rederived", self._score(o)["problems"])

    def test_complete_bundle_binding(self):
        self.assertIn("missing_mandatory_artifact:PHYSIOTRUST_E28C_COVERAGE.json",
                      self._score(self._obj(), drop=C.COVERAGE)["problems"])
        self.assertIn("bundle_listing_not_exact", self._score(self._obj(), extra_listing=True)["problems"])
        o = self._obj()
        o["elapsed_seconds"] = 1.0
        self.assertIn("artifact_hash_mismatch:physiotrust_e28c_study.json", self._score(o, stale_sums=True)["problems"])

    def test_structural_insufficient_support_is_scored_not_scientific(self):
        o = self._obj()
        a = o["E28C"]["analysis"]
        sup = a["support"]
        sup["usable_temporal_pairs"] = sup["candidate_pairs"] // 10
        sup["pair_share"] = sup["usable_temporal_pairs"] / sup["candidate_pairs"]
        sup["gate_passed"] = False
        a["insufficient_temporal_support"] = True
        for k in ("populations", "folds", "frozen", "insufficient_inner_support", "e27c_reproduction_decision_loss"):
            a.pop(k, None)
        lab = "insufficient_temporal_support"
        o["E28C"]["decisions"] = {"status": "decided", "label": lab, "label_safety": lab, "label_acquire": lab}
        out = self._score(o)
        self.assertEqual(out["status"], "scored", out["problems"])
        self.assertEqual(out["decision_class"], "structural_insufficient_support")
        o2 = copy.deepcopy(o)
        o2["E28C"]["decisions"]["label"] = "value_use_gain_excluded"   # cannot claim a negative
        self.assertIn("stored_label_differs_from_rederived", self._score(o2)["problems"])

    def test_pin_matches_frozen_protocol(self):
        self.assertEqual(S.PINNED_PROTOCOL_LF_SHA256, PIN)


if __name__ == "__main__":
    unittest.main()
