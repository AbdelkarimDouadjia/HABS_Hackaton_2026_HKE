"""E26C end-to-end on the synthetic raw release (20 s clips) + strict scorer adversarial checks."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from physiotrust import campaign_e26c as C
from physiotrust import synthetic_raw as SR
from physiotrust.verify import score_e26c as S

HERE = Path(C.__file__).resolve().parent
PIN = hashlib.sha256((HERE / "FREEZE_E26C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class EndToEndE26C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        with mock.patch.object(SR, "CLIP_S", 20.0):
            SR.write_release(root / "release", n_people=20, seed=71, clips=22, n_videos=24)
        cls.receipt = C.run(root / "release", root / "out", mounted=False, workers=2, n_surrogates=19)
        cls.path = root / "out" / C.REPORT
        cls.man = C.code_manifest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _score(self, obj=None):
        p = self.path if obj is None else Path(self.tmp.name) / "m.json"
        if obj is not None:
            p.write_text(json.dumps(obj), encoding="utf-8")
        return S.score(p, allow_fixture=True, expected_manifest=self.man, pinned_protocol=PIN)

    def test_completes_aggregate_only_eye_free_and_scores(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        a = r["E26C"]["analysis"]
        self.assertEqual(a["status"], "computed")
        self.assertFalse(a["insufficient_temporal_support"], a["support"])
        self.assertEqual(set(a["arms"]), S.ARMS)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        txt = self.path.read_text(encoding="utf-8")
        self.assertNotIn("participant_id", txt)
        self.assertNotIn("P90", txt)
        out = self._score()
        self.assertEqual(out["status"], "scored", out["problems"])

    def test_forged_label_and_fake_mount_refused(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        cur = o["E26C"]["decisions"]["label"]
        o["E26C"]["decisions"]["label"] = ("temporal_physiology_ordering_gain_supported"
                                           if cur != "temporal_physiology_ordering_gain_supported" else "inconclusive")
        self.assertIn("stored_label_differs_from_rederived", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["mode"] = "organizer_mount"
        self.assertIn("missing_external_trusted_provenance", self._score(o)["problems"])

    def test_tamper_and_malformed_detected(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E26C"]["analysis"]["contrasts"]["PT_vs_T:acc"]["mean"] += 0.03
        self.assertIn("contrast_not_arm_difference:PT_vs_T:acc", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E26C"]["analysis"]["design"]["untied_pairs"] = True
        self.assertIn("impossible_pair_counts", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E26C"]["analysis"]["insufficient_temporal_support"] = True
        self.assertIn("temporal_support_inconsistent", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["extraction"]["eye_access_violations"] = 1
        self.assertIn("eye_access_violations_not_exact_zero", self._score(o)["problems"])

    def test_pin_matches_frozen_protocol(self):
        self.assertEqual(S.PINNED_PROTOCOL_LF_SHA256, PIN)


if __name__ == "__main__":
    unittest.main()
