"""Deterministic regression tests for the offline demonstrator (no network, no browser).

    python -B -m unittest research/arena/challenger_a/final/jury/demo/test_demo.py
"""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations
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

    def test_nexus_decision_row(self):
        r = self.rows["NEXUS decision study"]
        self.assertEqual(r["status"], "measured")
        for frag in ("84.8% action, 31.5% wrong", "20.1% / 12.0%", "1.2523", "22.7% / 11.6%", "0.8374",
                     "-2.6 pt [-4.6, -0.6]", "18.7% vs one global width 16.5%", "no_decision_gain"):
            self.assertIn(frag, r["value"], frag)
        self.assertIn("100 previously exposed", r["scope"])
        self.assertIn("No review or acquisition saving is claimed", r["scope"])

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


def _sorted_finite(values):
    return sorted(v for v in values if math.isfinite(v))


# Python transliteration of the page's JavaScript mirror block, statement for statement.
def js_normal(r, prior, lam):
    den = len(r) + lam
    if len(r) == 0 or not math.isfinite(lam) or den <= 0:
        return prior
    s = 0.0
    for x in r:
        s += x - prior
    return prior + s / den


def js_median(r):
    z, n = sorted(r), len(r)
    h = n // 2
    return z[h] if n % 2 else (z[h - 1] + z[h]) / 2


def js_laplace(r, prior, lam):
    n = len(r)
    if n == 0 or not math.isfinite(lam):
        return prior
    if lam <= 0:
        return js_median(r)
    z = list(r) + [prior + (n - 2 * k) / lam for k in range(n + 1)]
    z.sort()
    return z[n]


def js_envelope(values, budget, prior, lam, kind):
    r = _sorted_finite(values)
    n, D = len(r), min(budget, len(r))
    f = js_laplace if kind == "laplace" else js_normal
    est, lows, ups = f(r, prior, lam), [], []
    if kind == "normal":
        c, lo, hi = [x - prior for x in r], [0.0], [0.0]
        for j in range(n):
            lo.append(lo[j] + c[j])
            hi.append(hi[j] + c[n - 1 - j])
        for d in range(D + 1):
            m = n - d
            den = m + lam
            if m == 0 or not math.isfinite(lam) or den <= 0:
                lows.append(prior); ups.append(prior); continue
            lows.append(prior + lo[m] / den); ups.append(prior + hi[m] / den)
    else:
        for d in range(D + 1):
            lows.append(f(r[:n - d], prior, lam)); ups.append(f(r[d:], prior, lam))
    li = ui = 0
    for d in range(1, D + 1):
        if lows[d] < lows[li]:
            li = d
        if ups[d] > ups[ui]:
            ui = d
    return {"estimate": est, "lower": min(lows[li], est), "upper": max(ups[ui], est), "argmin_d": li, "argmax_d": ui}


def _random_cases(seed=20261206, count=150):
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        n = rng.randint(0, 11)
        vals = [round(rng.gauss(0.3, 1.0), rng.choice([1, 2, 6])) for _ in range(n)]
        if n and rng.random() < 0.3:
            vals[rng.randrange(n)] = vals[0]                 # duplicates
        if n and rng.random() < 0.2:
            vals[rng.randrange(n)] = float("nan")            # missing values are excluded
        cases.append({"values": vals, "b": rng.randint(0, n + 2), "prior": rng.choice([0.0, -0.4, 0.25, 1.3]),
                      "lam": rng.choice([0.0, 0.5, 5.0, 20.0])})
    return cases


TOL = 1e-12


class ReferenceStabilityPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.html = build_demo.build(Path(cls.tmp.name) / "rs.html").read_text(encoding="utf-8")
        cls.rsd = _data(cls.html)["refstab"]
        cls.rs, cls.laplace_ok = build_demo.load_reference_stability()
        d = build_demo.RS_DEFAULT
        cls.default = {"values": d["values"], "prior": d["prior"], "lam": d["lam"]}
        cls.cases = [dict(cls.default, b=b) for b in range(len(d["values"]) + 2)] + _random_cases()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def module(self, c, kind):
        import numpy as np
        e = self.rs.envelope(np.array(c["values"], float), c["b"], prior=c["prior"], lam=c["lam"], kind=kind)
        return {"estimate": e.estimate, "lower": e.lower, "upper": e.upper, "argmin_d": e.argmin_d,
                "argmax_d": e.argmax_d}

    def assertEnvClose(self, got, want, msg):
        for k in ("estimate", "lower", "upper"):
            self.assertLess(abs(got[k] - want[k]), TOL, f"{msg} {k}: {got[k]} vs {want[k]}")

    def test_embedded_numbers_are_module_output(self):
        self.assertEqual(self.rsd["values"], build_demo.RS_DEFAULT["values"])
        self.assertEqual([r["b"] for r in self.rsd["python"]], list(range(len(self.rsd["values"]) + 1)))
        for row in self.rsd["python"]:
            want = self.module(dict(self.default, b=row["b"]), "normal")
            self.assertEqual(row["lower"], want["lower"], row["b"])
            self.assertEqual(row["upper"], want["upper"], row["b"])
            self.assertEqual((row["argmin_d"], row["argmax_d"]), (want["argmin_d"], want["argmax_d"]), row["b"])

    def test_embedded_numbers_match_js_formula(self):
        for row in self.rsd["python"]:
            got = js_envelope(self.rsd["values"], row["b"], self.rsd["prior"], self.rsd["lam"], "normal")
            self.assertLess(abs(got["lower"] - row["lower"]), TOL, row["b"])
            self.assertLess(abs(got["upper"] - row["upper"]), TOL, row["b"])

    def test_mirror_matches_module_normal(self):
        for i, c in enumerate(self.cases):
            got = js_envelope(c["values"], c["b"], c["prior"], c["lam"], "normal")
            want = self.module(c, "normal")
            self.assertEnvClose(got, want, f"case {i}")
            self.assertEqual((got["argmin_d"], got["argmax_d"]), (want["argmin_d"], want["argmax_d"]), f"case {i}")

    def test_mirror_matches_exhaustive_deletions(self):
        for i, c in enumerate(self.cases[:60]):
            r = _sorted_finite(c["values"])
            for kind, f in (("normal", js_normal), ("laplace", js_laplace)):
                reach = [f(sorted(r[j] for j in keep), c["prior"], c["lam"])
                         for d in range(min(c["b"], len(r)) + 1) for keep in combinations(range(len(r)), len(r) - d)]
                got = js_envelope(c["values"], c["b"], c["prior"], c["lam"], kind)
                self.assertLess(abs(got["lower"] - min(reach)), 1e-9, f"{kind} case {i}")
                self.assertLess(abs(got["upper"] - max(reach)), 1e-9, f"{kind} case {i}")

    def test_mirror_laplace_is_the_minimiser(self):
        """Subgradient optimality of argmin sum|r - t| + lam/2 (t - prior)^2 (independent of the module)."""
        for i, c in enumerate(self.cases):
            r, p, lam = _sorted_finite(c["values"]), c["prior"], c["lam"]
            if not r or lam <= 0:
                continue
            t = js_laplace(r, p, lam)
            below, above = sum(x < t for x in r), sum(x > t for x in r)
            ties = len(r) - below - above
            g = lam * (t - p) + below - above
            self.assertLessEqual(g - ties, 1e-9, f"case {i}")
            self.assertGreaterEqual(g + ties, -1e-9, f"case {i}")

    def test_mirror_matches_module_laplace(self):
        if not self.laplace_ok:
            self.skipTest("pandas/scipy unavailable: robust_rest_eb cannot be imported in this environment")
        for i, c in enumerate(self.cases):
            self.assertEnvClose(js_envelope(c["values"], c["b"], c["prior"], c["lam"], "laplace"),
                                self.module(c, "laplace"), f"case {i}")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_page_javascript_matches_module(self):
        """Runs the mirror block extracted from the built page under node; compares it with the module and the mirror."""
        m = re.search(r"// ---- reference-stability mirror:begin.*?// ---- reference-stability mirror:end ----", self.html, re.S)
        self.assertIsNotNone(m, "mirror block not found")
        runner = (m.group(0) + "\nconst cs = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
                  "const out = cs.map(c => { const v = c.values.map(x => x === null ? NaN : x);\n"
                  "  return [rsEnvelope(v, c.b, c.prior, c.lam, 'normal'), rsEnvelope(v, c.b, c.prior, c.lam, 'laplace')]; });\n"
                  "process.stdout.write(JSON.stringify(out));\n")
        payload = json.dumps([dict(c, values=[None if not math.isfinite(x) else x for x in c["values"]]) for c in self.cases])
        with tempfile.TemporaryDirectory() as td:
            js = Path(td) / "mirror.js"
            js.write_text(runner, encoding="utf-8")
            res = subprocess.run([shutil.which("node"), str(js)], input=payload, capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads(res.stdout)
        self.assertEqual(len(out), len(self.cases))
        for i, (c, (nrm, lap)) in enumerate(zip(self.cases, out)):
            want = self.module(c, "normal")
            self.assertEnvClose(nrm, want, f"node normal case {i}")
            self.assertEqual((nrm["argmin_d"], nrm["argmax_d"]), (want["argmin_d"], want["argmax_d"]), f"case {i}")
            self.assertEnvClose(lap, js_envelope(c["values"], c["b"], c["prior"], c["lam"], "laplace"), f"node laplace case {i}")
            if self.laplace_ok:
                self.assertEnvClose(lap, self.module(c, "laplace"), f"node laplace vs module case {i}")

    def test_coherent_shift_counterexample_changes_total_width(self):
        """Corrected claim (6 Dec 2026): with a fixed prior the total width is NOT shift-invariant in general."""
        import numpy as np
        e0 = self.rs.envelope(np.zeros(5), 1, prior=0.0, lam=5.0)
        e1 = self.rs.envelope(np.ones(5), 1, prior=0.0, lam=5.0)
        self.assertEqual(e0.width, 0.0)
        self.assertAlmostEqual(e1.width, 1 / 18, places=12)
        self.assertIn("1/18", self.html)
        self.assertNotIn("stays as narrow as before", self.html)
        self.assertNotIn("only if the deletion count attaining", self.html)

    def test_ambiguity_panel_uses_receipt_aggregates(self):
        import json as _j
        rg = _j.loads((build_demo.A / "dominion/E30C_REGRET_ANALYSIS.json").read_text(encoding="utf-8"))
        for s in ('id="amb"', "HYPOTHETICAL", "selects no method", "not an estimate of how often real HABS support",
                  "Sensitivity is not identification"):
            self.assertIn(s, self.html)
        self.assertIn(f'"ranking":{_j.dumps(rg["max_regret_ranking"], separators=(",", ":"))}', self.html)

    def test_safety_frontier_panel_is_synthetic_and_matches_its_source(self):
        import json as _j
        fr = _j.loads((build_demo.A / "leviathan/e32a/SYNTHETIC_FRONTIER.json").read_text(encoding="utf-8"))
        psf = _data(self.html)["psf"]
        self.assertEqual(set(psf["arms"]), set(fr["arms"]))
        for a, v in fr["arms"].items():
            self.assertEqual(psf["arms"][a], [v["clean"], v["max_regret"], v["effective_parameters"]])
        self.assertEqual(psf["cap"], fr["clean_cap"])
        self.assertIn("SYNTHETIC", psf["label"])
        for s in ('id="psf"', "SYNTHETIC EXAMPLE", "E32A has not been run", "not an absolute accuracy guarantee",
                  "does not transfer", "window.__psfcheck", 'aria-labelledby="h-psf"'):
            self.assertIn(s, self.html)

    def test_coherent_shift_leaves_per_d_width(self):
        """A common shift moves the estimate by n/(n+lam) and leaves each per-d width unchanged (normal rule)."""
        import numpy as np
        d = build_demo.RS_DEFAULT
        v, n = np.array(d["values"], float), len(d["values"])
        for b in range(n + 1):
            e0 = self.rs.envelope(v, b, prior=d["prior"], lam=d["lam"])
            e1 = self.rs.envelope(v + 1, b, prior=d["prior"], lam=d["lam"])
            self.assertAlmostEqual(e1.estimate - e0.estimate, n / (n + d["lam"]), places=12)
            for k in range(len(e0.lower_by_d)):
                self.assertAlmostEqual(e1.upper_by_d[k] - e1.lower_by_d[k], e0.upper_by_d[k] - e0.lower_by_d[k], places=12)

    def test_default_example_shows_both_rule_outcomes(self):
        rows = {r["b"]: r for r in self.rsd["python"]}
        p = self.rsd["prior"]
        self.assertFalse(rows[self.rsd["b"]]["lower"] <= p <= rows[self.rsd["b"]]["upper"], "default b should keep the estimate")
        self.assertTrue(any(r["lower"] <= p <= r["upper"] for r in rows.values()), "some b should trigger the fallback")

    def test_labels_limits_and_accessibility(self):
        h = self.html
        for s in ("Synthetic illustration", "SYNTHETIC EXAMPLE", "invented numbers",
                  "bounds deletions only, not replaced or corrupted values",
                  "does not identify the true reference", "cannot identify the cause of a coherent shift",
                  "minimises the worst-case distance to any reachable estimate, not prediction error",
                  "not a confidence interval", "not the frozen operational rule", "Fallback to the population prior",
                  'id="rs-shift"', 'label for="rs-b"', 'label for="rs-prior"', 'label for="rs-lam"', 'tabindex="0"',
                  'role="slider"', "ArrowRight", "zero valid values: the estimate is the prior"):
            self.assertIn(s, h, s)
        self.assertNotIn("@import", h)
        self.assertIsNone(re.search(r"url\(\s*['\"]?https?:", h))
        row = next(r for r in _data(h)["rows"] if r["id"] == "Reference stability")
        self.assertEqual(row["status"], "synthetic")
        self.assertEqual(_data(h)["sources"][row["source"]]["path"], "physiotrust/reference_stability.py")


if __name__ == "__main__":
    unittest.main()
