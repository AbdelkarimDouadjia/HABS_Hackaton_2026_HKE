"""Synthetic tests for Campaign E17 (information-time validity, raw pathway) and its scorer.

Fixtures test the code only; they carry no scientific weight. The fixture's CURATED tree is a copy of PREPROCESSED,
so both pathways must agree exactly.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e17 as C17
from physiotrust import cloud
from physiotrust import score_e17 as S17
from physiotrust.raw import extract as X
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=40)
        shutil.copytree(root / "release" / "PREPROCESSED", root / "release" / "CURATED")
        (root / "release" / "PREPROCESSED" / "PIPELINE.md").write_text("Zero-phase filtfilt band-pass, ICA cleaning.",
                                                                     encoding="utf-8")
        cls.root = root / "release"
        cls.receipt = C17.run(cls.root, root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_completes_and_pathways_agree_exactly(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", (r.get("stages"), r.get("job_status")))
        a = r["part_a"]
        self.assertEqual(a["curated_complete_recordings"], a["eligible_recordings"])
        doc, = a["preprocessed_documentation"]
        self.assertTrue(doc["keywords"]["zero_phase"] and doc["keywords"]["ica"])
        self.assertNotIn("Zero-phase", json.dumps(r))  # no document text leaves the job
        ev = r["E17"]["replication"]["evaluation"]
        self.assertEqual(ev["P"]["cov90"], ev["C"]["cov90"])
        self.assertEqual(ev["gain_delta_C_minus_P"], 0.0)
        for t, n in r["E17"]["replication"]["agreement"]["targets"].items():
            if n["pearson_r"] is not None:
                self.assertAlmostEqual(n["pearson_r"], 1.0, places=9, msg=t)
        for tier in C17.TIERS:
            self.assertEqual(r["E17"]["prefix"][tier]["calibration_rows_differing"], 0, tier)
            self.assertGreater(r["E17"]["prefix"][tier]["query_rows_changed_share"], 0.5, tier)
        self.assertNotIn("participant_id", (self.out / C17.REPORT).read_text(encoding="utf-8"))

    def test_zeroing_affects_queries_but_not_calibration_rows(self):
        rec = sorted(X.inventory(self.root, frozenset(), prospective=True)[0], key=lambda r: r.bdf.name)[0]
        cfg = cloud.config()
        ref, _ = C17._measure(rec, cfg)
        cutoff = min(float(r["start_s"]) for r in ref if int(r["order"]) >= C17.FIRST_QUERY_ORDER)
        pert, _ = C17._measure(rec, cfg, lambda p, s, **kw: C17.ZeroAfterReader(p, s, cutoff_s=cutoff, **kw))
        by = {int(r["marker"]): r for r in pert}
        cols = X.FEATURES + X.QUALITY
        early = [r for r in ref if int(r["order"]) < C17.FIRST_QUERY_ORDER]
        late = [r for r in ref if int(r["order"]) >= C17.FIRST_QUERY_ORDER]
        self.assertTrue(early and late)
        self.assertTrue(all(all(C17._same(r.get(c), by[int(r["marker"])].get(c)) for c in cols) for r in early))
        self.assertTrue(any(not all(C17._same(r.get(c), by[int(r["marker"])].get(c)) for c in cols) for r in late))

    def test_scorer_rederives_labels_and_refuses_tampering(self):
        self.assertEqual(S17.score(self.receipt, allow_fixture=True)["status"], "scored")
        bad = json.loads(json.dumps(self.receipt))
        bad["E17"]["decisions"]["H2"] = "made_up"
        self.assertIn("H2:stored_label_mismatch", S17.score(bad, allow_fixture=True)["problems"])
        self.assertEqual(S17.score(self.receipt)["status"], "refused")


class PartlyReadableCurated(unittest.TestCase):
    """A2: only 3 people have CURATED files, so the CURATED pathway cannot calibrate; the job must still complete."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=40)
        pre = root / "release" / "PREPROCESSED"
        for d in sorted(p for p in pre.iterdir() if p.is_dir())[:3]:
            shutil.copytree(d, root / "release" / "CURATED" / d.name)
        cls.receipt = C17.run(root / "release", root / "out", mounted=False, workers=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_job_completes_and_scores_as_insufficient(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", (r.get("stages"), r.get("job_status")))
        self.assertEqual(r["E17"]["decisions"]["H2"], "insufficient_curated_pathway")
        self.assertEqual(S17.score(r, allow_fixture=True)["status"], "scored")


class Units(unittest.TestCase):
    def test_decide_rules(self):
        def rep(cov, gc, d):
            return {"evaluation": {"C": {"cov90": cov, "gain_ci95": gc}, "gain_delta_ci95": d, "matched_ids": 60}}
        self.assertEqual(C17.decide(None, rep(0.91, [0.02, 0.05], [-0.01, 0.02])),
                         {"H1": "raw_intervals_calibrated", "H2": "gain_reproduced_on_raw",
                          "prefix": {"CURATED": "insufficient", "PREPROCESSED": "insufficient"}})
        self.assertEqual(C17.decide(None, rep(0.85, [0.0, 0.01], [-0.06, -0.01]))["H2"], "raw_gain_smaller")
        self.assertEqual(C17.decide(None, rep(0.85, [0.0, 0.01], [-0.06, -0.01]))["H1"], "raw_intervals_miscalibrated")
        self.assertEqual(C17.decide(None, rep(0.9, [0.02, 0.05], [-0.05, 0.02]))["H2"], "inconclusive")
        few = rep(0.91, [0.02, 0.05], [-0.01, 0.02])
        few["evaluation"]["matched_ids"] = 5  # A2: too few matched participants
        self.assertEqual(C17.decide(None, few)["H2"], "insufficient_curated_pathway")
        none = C17.decide(None, {"evaluation": None})  # A1: no CURATED rows is scored, not crashed
        self.assertEqual((none["H1"], none["H2"]), ("insufficient_no_curated_rows",) * 2)

    def test_zero_after_reader_zeroes_only_the_future(self):
        class Fake:
            def readSignal(self, k, start=0, n=None):  # noqa: N802
                return np.arange(start, start + 10, dtype=float) + 1.0

            def getSampleFrequency(self, k):  # noqa: N802
                return 1.0
        r = object.__new__(C17.ZeroAfterReader)
        r._cutoff = 5.0
        orig = (C17.G.GuardedReader.readSignal, C17.G.GuardedReader.getSampleFrequency)
        try:
            C17.G.GuardedReader.readSignal = lambda self, k, *a, **kw: Fake().readSignal(k, *a, **kw)
            C17.G.GuardedReader.getSampleFrequency = lambda self, k: 1.0
            v = r.readSignal(0, 2)
        finally:  # restore both, so no other test sees the patch
            C17.G.GuardedReader.readSignal, C17.G.GuardedReader.getSampleFrequency = orig
        np.testing.assert_array_equal(v[:3], [3.0, 4.0, 5.0])  # indices 2, 3, 4 are before the cutoff
        self.assertTrue((v[3:] == 0).all())


if __name__ == "__main__":
    unittest.main()
