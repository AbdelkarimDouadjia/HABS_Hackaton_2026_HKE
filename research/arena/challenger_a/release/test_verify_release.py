"""Tests for the fail-closed release verifier (no network).

    python -B -m unittest research/arena/challenger_a/release/test_verify_release.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_release_manifest as mm  # noqa: E402
import verify_release as vr  # noqa: E402


def scan(text: str, prose: bool = True) -> list[str]:
    rep = vr.Report()
    vr.scan_text("x", text, rep, prose=prose)
    return rep.failures


def claims_failures(reg: dict) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "CLAIMS.json"
        p.write_text(json.dumps(reg), encoding="utf-8")
        rep = vr.Report()
        vr.check_claims(rep, p)
        return rep.failures


class Detectors(unittest.TestCase):
    def test_stale_status(self):
        self.assertTrue(any("stale-status" in f for f in scan("E27C: frozen, not executed.")))
        self.assertTrue(any("stale-status" in f for f in scan("Temporal physiology (E26C) Pending.")))
        self.assertTrue(any("stale-status" in f for f in scan("This is a hypothesis about E27C.")))
        self.assertFalse(scan("E27C was executed once and strict-scored."))

    def test_placeholders_and_nonfinite(self):
        self.assertTrue(any("placeholder" in f for f in scan("Value: TBD")))
        self.assertTrue(any("placeholder" in f for f in scan("Lorem ipsum dolor")))
        self.assertTrue(any("nonfinite" in f for f in scan("mean NaN [0.1, 0.2]")))
        self.assertTrue(any("nonfinite" in f for f in scan("upper bound inf")))
        self.assertFalse(scan("IEEE Trans Inf Theory; information"))

    def test_credentials(self):
        fake_gh = "ghp_" + "A" * 30
        fake_job = "0123abcd-0000-1111-2222-333344445555--20261205T203320-879f38"
        self.assertTrue(scan(fake_gh, prose=False))
        self.assertTrue(scan("x?sv=2026-01-01&ss=b&sig=" + "Q" * 20, prose=False))
        self.assertTrue(scan("AccountKey=" + "k" * 40, prose=False))
        self.assertTrue(scan(fake_job, prose=False))
        self.assertFalse(scan("<TEAM_KEY>--20261205T203320-879f38", prose=False))

    def test_gpu_and_overclaims(self):
        self.assertTrue(any("gpu-claim" in f for f in scan("The model was trained on the H100.")))
        self.assertTrue(any("gpu-claim" in f for f in scan("We used the GPU for speed.")))
        self.assertFalse(scan("Computed on CPU although an H100 was visible; no CUDA use is claimed."))
        self.assertFalse(scan("Did you use the GPU?"))
        self.assertTrue(any("overclaim" in f for f in scan("PhysioTrust is deployment-ready.")))
        self.assertFalse(scan("No ranking against other teams is claimed; it is not deployment-ready."))

    def test_html_text_keeps_text_after_bare_lt(self):
        self.assertIn("decision theory [1–3]", vr.html_text("<p>only if k < r(p). This is decision theory [1–3].</p>"))

    def test_resolve(self):
        obj = {"claims": [{"id": "A", "v": [1, 2]}, {"id": "B", "v": [3]}]}
        self.assertEqual(vr.resolve(obj, ["claims", {"id": "B"}, "v", 0]), 3)
        with self.assertRaises(KeyError):
            vr.resolve(obj, ["claims", {"id": "C"}])


class Claims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = vr.load_json(HERE / "CLAIMS.json")

    def test_real_registry_passes(self):
        self.assertEqual(claims_failures(self.reg), [])

    def test_value_mismatch_fails(self):
        reg = copy.deepcopy(self.reg)
        c = next(c for c in reg["claims"] if c["id"] == "E27C-Q1")
        c["checks"][0]["expected"] += 0.001
        self.assertTrue(any("E27C-Q1" in f for f in claims_failures(reg)))

    def test_missing_field_fails(self):
        reg = copy.deepcopy(self.reg)
        del reg["claims"][0]["limits"]
        self.assertTrue(any("missing fields" in f for f in claims_failures(reg)))

    def test_unknown_class_and_missing_receipt_fail(self):
        reg = copy.deepcopy(self.reg)
        reg["claims"][0]["evidence_class"] = "proven"
        reg["claims"][1]["receipt"] = "research/arena/challenger_a/nope.json"
        f = claims_failures(reg)
        self.assertTrue(any("unknown evidence_class" in x for x in f))
        self.assertTrue(any("receipt missing" in x for x in f))

    @staticmethod
    def _as_untested(reg, cid="E28C"):
        """Turn one claim back into an 'untested' placeholder (E28C has since run, so no real claim is untested)."""
        c = next(c for c in reg["claims"] if c["id"] == cid)
        c.update({"evidence_class": "untested", "value": None, "uncertainty": None, "receipt": None, "checks": [],
                  "revisions": []})
        return c

    def test_untested_with_present_result_fails(self):
        reg = copy.deepcopy(self.reg)
        self._as_untested(reg)
        reg["optional_result_files"]["E28C"] = "research/arena/challenger_a/release/CLAIMS.json"  # exists
        self.assertTrue(any("marked untested" in f for f in claims_failures(reg)))

    def test_untested_with_value_fails(self):
        reg = copy.deepcopy(self.reg)
        c = self._as_untested(reg)
        c["value"] = 0.01
        self.assertTrue(any("untested claims must have no" in f for f in claims_failures(reg)))

    def test_unknown_revision_fails(self):
        reg = copy.deepcopy(self.reg)
        c = next(c for c in reg["claims"] if c["id"] == "E27C-Q1")
        c["revisions"] = ["0" * 40]
        self.assertTrue(any("not found in git" in f for f in claims_failures(reg)))

    def test_nonfinite_json_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "CLAIMS.json"
            p.write_text('{"claims": [{"value": NaN}]}', encoding="utf-8")
            rep = vr.Report()
            vr.check_claims(rep, p)
            self.assertTrue(rep.failures)


class Manifest(unittest.TestCase):
    def test_roundtrip(self):
        e = {"a/b.md": "0" * 64, "c.png": "1" * 64}
        self.assertEqual(mm.parse(mm.render(e)), e)

    def test_lf_normalisation(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.md", Path(d) / "b.md"
            a.write_bytes(b"x\r\ny\r\n")
            b.write_bytes(b"x\ny\n")
            self.assertEqual(mm.digest(a), mm.digest(b))


class RealRelease(unittest.TestCase):
    def test_release_verifies(self):
        rep = vr.run()
        self.assertEqual(rep.failures, [], "\n".join(rep.failures))


if __name__ == "__main__":
    unittest.main()
