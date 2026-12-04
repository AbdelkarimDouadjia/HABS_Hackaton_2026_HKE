"""Synthetic & integration tests for Campaign E20 (FREEZE_E20.md), Last-Exit-Tree surrogate, and fail-closed scorer.

Fixtures verify software mechanics, invariants, and schemas only; they carry no empirical HABS weight.
"""
from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e20 as C20
from physiotrust import e20_surrogate as SURR
from physiotrust import e20_temporal as E20T
from physiotrust import score_e20 as S20
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


class UnitsE20(unittest.TestCase):
    def test_last_exit_tree_exact_rational_probabilities_and_benchmark(self):
        res = SURR.verify_last_exit_tree_exactness_and_benchmark(seed=20261203)
        self.assertTrue(res["deterministic_fixtures_5_passed"])
        self.assertEqual(res["random_120_mismatches"], 0)
        self.assertTrue(res["invalid_degenerate_rejected"])
        b = res["benchmark_100_chains_250_states_39_surrogates"]
        self.assertEqual(b["total_sequences"], 3900)
        self.assertGreater(b["speedup_factor_over_whittle_best"], 5.0)

    def test_degenerate_and_artifact_gap_segmentation(self):
        # Degenerate zero-variance chain must not manufacture extreme z-scores
        deg = SURR.whittle_standardized_jump_cmi([[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]], n_states=3, n_surrogates=19)
        self.assertTrue(deg["valid"])
        self.assertTrue(deg["degenerate_null"])
        self.assertEqual(deg["z_score"], 0.0)

        # Low-support triples (< 8) marked valid=False cleanly
        low = SURR.whittle_standardized_jump_cmi([[0, 1, 2, 0]], n_states=3, n_surrogates=19, min_triples=8)
        self.assertFalse(low["valid"])

        # Artifact seconds inside continuous EEG must split clean segments (never bridge across gaps)
        fs = 250
        dur = 10.0
        n = int(dur * fs)
        t = np.arange(n) / fs
        sig = np.vstack([np.sin(2 * np.pi * (8.0 + 0.5 * c) * t + c) * 15.0 for c in range(6)])
        # Corrupt middle seconds [4..6] with large 500 uV artifact
        sig[:, 4 * fs : 6 * fs] += 500.0
        segs, qual = E20T._extract_clean_gfp_segments(sig, fs=fs, duration=dur)
        self.assertLess(qual, 0.9)
        self.assertGreaterEqual(len(segs), 2)

    def test_stage0_gate_rejects_low_support_and_mounted_thresholds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "rel"
            write_release(root, n_people=6, seed=9)
            cfg = C20.cloud.config()
            recs, _, _ = E20T.X.inventory(root, frozenset(), prospective=False)
            # Mounted threshold (150 participants, 200 videos) must fail-closed on tiny release
            rep, _ = E20T.stage0_metadata_audit(recs, cfg, min_participants=150, min_videos=200)
            self.assertFalse(rep["stage0_passed"])
            self.assertEqual(rep["eye_access_violations"], 0)
            self.assertTrue(any("participants=" in r for r in rep["stop_reasons"]))


class EndToEndE20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=12, seed=71)
        cls.receipt = C20.run(root / "release", root / "out", mounted=False, workers=2, n_surrogates=19)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e20_end_to_end_completes_and_scores_cleanly(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertTrue(r["stage0"]["stage0_passed"])
        a = r["E20"]["analysis"]
        prim = a["primary_person_disjoint_5fold"]
        self.assertIn("T3_minus_T2", prim["contrasts"])
        self.assertIn("paired_real_minus_surr_differential", prim["contrasts"])
        self.assertEqual(
            prim["within_video_randomization_sensitivity_only"]["status_label"],
            "sensitivity_only_conditional_on_ratings",
        )
        self.assertFalse(prim["within_video_randomization_sensitivity_only"]["is_primary_type1_guarantee"])
        if a["strict_crossed_participant_x_theme"].get("available"):
            self.assertTrue(a["strict_crossed_participant_x_theme"]["participant_and_theme_disjoint_verified"])

        text = (self.out / C20.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertTrue((self.out / "SHA256SUMS.txt").exists())

        scored = S20.score(r, allow_fixture=True)
        self.assertEqual(scored["status"], "scored", scored)
        # Mounted mode must refuse fixture receipt and enforce >= 150 participants
        self.assertEqual(S20.score(r)["status"], "refused")

        bad = json.loads(json.dumps(r))
        bad["E20"]["decisions"]["primary_e20_status"] = "fabricated"
        self.assertIn("primary_e20_status:stored_label_mismatch", S20.score(bad, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
