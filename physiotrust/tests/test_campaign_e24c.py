"""E24C Part M end-to-end on the synthetic raw release fixture + strict scorer adversarial checks."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from physiotrust import campaign_e24c as C
from physiotrust.synthetic_raw import write_release
from physiotrust.verify import score_e24c as S

HERE = Path(C.__file__).resolve().parent
PIN = hashlib.sha256((HERE / "FREEZE_E24C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class EndToEndE24C(unittest.TestCase):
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
        self.assertIn(r["E24C"]["status"], ("computed",), r["E24C"])
        a = r["E24C"]["analysis"]
        self.assertEqual(a["status"], "computed", a.get("status"))
        self.assertEqual(set(a["arms"]), S.ARMS)
        self.assertNotIn("participant_id", self.path.read_text(encoding="utf-8"))
        out = self._score()
        self.assertEqual(out["status"], "scored", out["problems"])

    def test_forged_label_and_fake_mount_refused(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        cur = o["E24C"]["decisions"].get("label")
        o["E24C"]["decisions"]["label"] = ("physiology_ordering_gain_supported"
                                             if cur != "physiology_ordering_gain_supported" else "inconclusive")
        self.assertIn("stored_label_differs_from_rederived", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["mode"] = "organizer_mount"
        self.assertIn("missing_external_trusted_provenance", self._score(o)["problems"])

    def test_tamper_and_malformed_detected(self):
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E24C"]["analysis"]["contrasts"]["PH1_vs_T:acc"]["mean"] += 0.03
        self.assertIn("contrast_not_arm_difference:PH1_vs_T:acc", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E24C"]["analysis"]["design"]["untied_pairs"] = True
        self.assertIn("impossible_pair_counts", self._score(o)["problems"])
        o = json.loads(self.path.read_text(encoding="utf-8"))
        o["E24C"]["analysis"]["donor_control"]["passes"] = not o["E24C"]["analysis"]["donor_control"]["passes"]
        self.assertIn("donor_control_pass_flag_inconsistent", self._score(o)["problems"])

    def test_pin_matches_frozen_protocol(self):
        self.assertEqual(S.PINNED_PROTOCOL_LF_SHA256, PIN)


if __name__ == "__main__":
    unittest.main()
