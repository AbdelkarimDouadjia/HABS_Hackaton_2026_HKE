"""E23C Part M end-to-end on the synthetic raw release fixture + strict scorer adversarial checks."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from physiotrust import campaign_e23c as C
from physiotrust.synthetic_raw import write_release
from physiotrust.verify import score_e23c as S

HERE = Path(C.__file__).resolve().parent
PIN = hashlib.sha256((HERE / "FREEZE_E23C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class EndToEndE23C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=20, seed=71, clips=22, n_videos=24)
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

    def test_completes_aggregate_only_and_scores(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        self.assertEqual(r["E23C"]["status"], "computed", r["E23C"])
        a = r["E23C"]["analysis"]
        self.assertEqual(a["status"], "computed", a.get("status"))
        self.assertLess(a["dd"]["cal5_identity_max_abs_dev"], 1e-9)
        self.assertIn("c1", a["e22_closure"])
        self.assertIn("first_exposure_audit", a)
        self.assertNotIn("participant_id", self.path.read_text(encoding="utf-8"))
        out = self._score()
        self.assertEqual(out["status"], "scored", out["problems"])

    def test_forged_label_and_fake_mount_refused(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        cur = o["E23C"]["decisions"].get("primary_e23c_status")
        o["E23C"]["decisions"]["primary_e23c_status"] = ("interaction_gain_supported"
                                                         if cur != "interaction_gain_supported" else "inconclusive")
        self.assertIn("stored_primary_e23c_status_differs_from_rederived", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["mode"] = "organizer_mount"
        probs = self._score(o)["problems"]
        self.assertIn("missing_external_trusted_provenance", probs)
        self.assertIn("e22_arm_reproduction_failed", probs)

    def test_contrast_tamper_detected(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E23C"]["analysis"]["dd"]["contrasts"]["T1DC_minus_T0DC"]["mean"] += 0.03
        self.assertIn("contrast_not_arm_difference:T1DC_minus_T0DC", self._score(o)["problems"])


if __name__ == "__main__":
    unittest.main()
