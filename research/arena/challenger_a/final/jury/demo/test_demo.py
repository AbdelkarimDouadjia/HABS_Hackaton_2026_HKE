"""Deterministic regression tests for the offline demonstrator (no network, no browser).

    python -B -m unittest research/arena/challenger_a/final/jury/demo/test_demo.py
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_demo  # noqa: E402


def _data(html: str) -> dict:
    m = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    assert m, "embedded DATA not found"
    return json.loads(m.group(1))


class DemoBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        a = build_demo.build(Path(cls.tmp.name) / "a.html")
        b = build_demo.build(Path(cls.tmp.name) / "b.html")
        cls.html = a.read_text(encoding="utf-8")
        cls.html_b = b.read_text(encoding="utf-8")
        cls.data = _data(cls.html)
        cls.rows = {r["id"]: r for r in cls.data["rows"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_deterministic(self):
        self.assertEqual(self.html, self.html_b)

    def test_committed_output_is_current(self):
        committed = (HERE / "index.html").read_text(encoding="utf-8")
        self.assertEqual(committed, self.html, "index.html is stale: run build_demo.py")

    def test_offline(self):
        self.assertIsNone(re.search(r"(src|href)=\"https?://", self.html))
        self.assertNotIn("fetch(", self.html)

    def test_evidence_classes(self):
        self.assertEqual(self.data["class_order"], ["validated", "measured", "classical-math", "synthetic", "untested"])
        for r in self.data["rows"]:
            self.assertIn(r["status"], self.data["classes"], r["id"])
            if r["status"] == "untested":
                self.assertIsNone(r["source"], r["id"])
                self.assertIn("Not yet run", r["value"])
            else:
                self.assertIn(r["source"], self.data["sources"], r["id"])

    def test_no_stale_status(self):
        low = self.html.lower()
        for phrase in ("hypothesis", "not executed", "being frozen", "no e27c result", "no outcome exists"):
            self.assertNotIn(phrase, low, phrase)

    def test_e27c_numbers(self):
        v = self.rows["E27C"]["value"]
        self.assertIn("-0.04 pt [-0.37, +0.23]", v)
        self.assertIn("+0.11 pt [-0.31, +0.57]", v)
        self.assertIn("same_horizon_physiology_gain_excluded", v)
        self.assertIn("temporal_order_gain_excluded", v)
        self.assertEqual(self.rows["E27C"]["status"], "measured")

    def test_reversal_accounting(self):
        v = self.rows["E27C accounting"]["value"]
        for s in ("T 0.2647", "P 0.2657", "O 0.2662", "2.22%", "1.09% correct", "1.13% incorrect", "cost 0.35"):
            self.assertIn(s, v)
        a = self.data["acct"]
        self.assertAlmostEqual(a["cor"] + a["inc"], a["rev"], places=12)

    def test_e19_tradeoff(self):
        v = self.rows["E19-C"]["value"]
        for s in ("7.44", "9.52", "21.87% fewer", "7.1034", "FIXED_K5 8.3928", "K5, not K10", "2.3187x",
                  "Not equal-quality evidence", "no global Pareto claim"):
            self.assertIn(s, v)
        p = self.rows["E19"]["value"]
        for s in ("0.9083", "[0.8532, 0.9541]", "useful-and-covered 0.90799", "worst-modality coverage 0.94094"):
            self.assertIn(s, p)
        self.assertIn("109 sessions, 4,195 queries", self.rows["E19"]["scope"])

    def test_optional_campaigns_never_invented(self):
        for key, rid in (("e28c", "E28C"), ("e29c", "E29C")):
            present = (build_demo.A / build_demo.OPTIONAL[key]).is_file()
            ids = [r for r in self.rows if r.startswith(rid)]
            self.assertEqual(len(ids), 1, rid)
            r = self.rows[ids[0]]
            if present:
                self.assertTrue(r["value"].startswith("As given in its"), rid)
            else:
                self.assertEqual(r["status"], "untested", rid)

    def test_no_credentials_or_key_prefixed_ids(self):
        for pat in (r"ghp_[A-Za-z0-9]{20,}", r"\bhf_[A-Za-z0-9]{20,}", r"sig=[A-Za-z0-9%]{10,}", r"AccountKey=",
                    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}--20\d{2}"):
            self.assertIsNone(re.search(pat, self.html), pat)


if __name__ == "__main__":
    unittest.main()
