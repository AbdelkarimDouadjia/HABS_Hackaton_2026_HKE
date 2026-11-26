"""End-to-end synthetic tests for Campaign E6-E7 (Day-1 coverage, 4-cohort LOCO, E7 modality mechanism, scorer)."""
from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e6_e7 as C67
from physiotrust import score_e6_e7 as S67
from physiotrust import synthetic_raw as SR

warnings.simplefilter("ignore")


def _write_multiday_release(root: Path, n_people: int = 32, cohorts=("2", "3", "4", "5"), seed: int = 31) -> Path:
    """Write a synthetic raw release with Day-1 recordings across all 4 cohorts and Day-2 recordings in cohorts 2 & 3."""
    root = Path(root)
    (root / "PREPROCESSED").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    n_videos, clips = 24, 16
    videos = SR._videos(n_videos)
    effects = rng.normal(0, 1, n_videos)
    eye_rng = np.random.default_rng([seed, 99])
    with (root / "markers.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["Start Marker", "End Marker", "Emotion or task"])
        for v in videos:
            w.writerow([v["start"], v["end"], v["category"]])
            w.writerow([v["start"] + 30, v["end"] + 30, v["category"]])
    labels = []
    for i in range(n_people):
        code = f"P{9101 + i}"
        cohort = cohorts[i % len(cohorts)]
        days = (1, 2) if cohort in ("2", "3") else (1,)
        person = {"alpha": rng.uniform(3, 9), "eeg_noise": rng.uniform(5, 10), "hr": rng.uniform(60, 85),
                  "eda": rng.uniform(1.0e5, 4.0e5), "qrs": rng.uniform(0.8, 1.6), "resp": rng.uniform(2, 6),
                  "react": rng.uniform(0.5, 1.5)}
        folder = root / "PREPROCESSED" / code
        folder.mkdir()
        for day in days:
            chosen = list(rng.choice(n_videos, clips - 1, replace=False))
            chosen.insert(int(rng.integers(11, clips)), chosen[int(rng.integers(0, 4))])
            events, annotations, meta_events, seen, trials = [], [], [], set(), []
            for order, v in enumerate(chosen):
                onset = SR.LEAD_S + order * (SR.CLIP_S + SR.GAP_S)
                shift = 30 if v in seen else 0
                seen.add(v)
                start, end = videos[v]["start"] + shift, videos[v]["end"] + shift
                trials.append((v, start, end))
                events.append((onset, effects[v] * person["react"]))
                annotations += [(onset, str(start)), (onset + SR.CLIP_S, str(end))]
                meta_events.append({"trial_type": "emotion_video", "onset_s": SR.VIDEO_ORIGIN + onset,
                                    "marker_id": start, "media_file": f"stimuli\\{videos[v]['video']}"})
            seconds = int(SR.LEAD_S + clips * (SR.CLIP_S + SR.GAP_S) + 4)
            stem = f"{code}_day-{day}"
            sig, head = SR._signals(rng, seconds, person, events, eye_rng)
            SR._write_bdf(folder / f"{stem}_task-emotion-video_multimodal.bdf", sig, head, annotations)
            rest_sig, rest_head = SR._signals(rng, SR.REST_S, person, [], eye_rng)
            SR._write_bdf(folder / f"{stem}_task-resting-state_multimodal.bdf", rest_sig, rest_head)
            for task in ("emotion-video", "resting-state"):
                (folder / f"{stem}_task-{task}_multimodal.record_map").write_text(
                    json.dumps(SR._record_map(True, len(SR.EEG))), encoding="utf-8")
            metadata = {"dataset_export": {"participant_id": code, "day": f"day{day}", "segments": {
                "emotion-video": {"metadata_time_origin_s": SR.VIDEO_ORIGIN},
                "resting-state": {"metadata_time_origin_s": 0.0, "duration_s": float(SR.REST_S),
                                  "file": f"{stem}_task-resting-state_multimodal.bdf",
                                  "record_map": f"{stem}_task-resting-state_multimodal.record_map"}}},
                "events": meta_events}
            (folder / f"{stem}_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            for v, start, end in trials:
                labels.append({"participant_id": code, "day": day, "start_marker": start, "end_marker": end,
                               "video": f"stimuli/{videos[v]['video']}", "video_theme": videos[v]["theme"],
                               "cohort": cohort, "rating_arousal": int(rng.integers(1, 10)),
                               "rating_valence": int(rng.integers(1, 10)),
                               "final_emotion_label": videos[v]["category"]})
    with (root / "labels_train.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    return root


class HolmAndManifestTests(unittest.TestCase):
    def test_holm_bonferroni_exact_step_down(self):
        adj = C67._holm_bonferroni({"A": 0.005, "B": 0.02, "C": 0.04, "D": 0.50})
        self.assertAlmostEqual(adj["A"], 0.02, places=12)
        self.assertAlmostEqual(adj["B"], 0.06, places=12)
        self.assertAlmostEqual(adj["C"], 0.08, places=12)
        self.assertAlmostEqual(adj["D"], 0.50, places=12)
        adj_none = C67._holm_bonferroni({"A": 0.01, "B": None, "C": 0.04})
        self.assertAlmostEqual(adj_none["A"], 0.02, places=12)
        self.assertIsNone(adj_none["B"])
        self.assertAlmostEqual(adj_none["C"], 0.04, places=12)

    def test_manifest_is_posix_sorted(self):
        m = C67.code_manifest()
        self.assertIn("FREEZE_E6_E7.md", m["files"])
        import hashlib
        expect = hashlib.sha256("".join(f"{k}\t{m['files'][k]}\n" for k in sorted(m["files"])).encode()).hexdigest()
        self.assertEqual(m["sha256"], expect)

    def test_vectorized_bootstrap_spearman_matches_scipy_with_ties(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(7)
        x = np.round(rng.normal(0, 1, 20), 1)  # deliberate ties
        y = 0.6 * x + np.round(rng.normal(0, 0.5, 20), 1)
        vec = C67._boot_spearman_and_p(x, y, seed=1234)
        idx = np.random.default_rng(1234).integers(0, len(x), (4000, len(x)))
        ref = []
        for row in idx:
            xb, yb = x[row], y[row]
            if np.std(xb) <= 1e-12 or np.std(yb) <= 1e-12:
                continue
            r = spearmanr(xb, yb).statistic
            if np.isfinite(r):
                ref.append(float(r))
        ref_arr = np.asarray(ref, dtype=float)
        lo, hi = np.quantile(ref_arr, [0.025, 0.975])
        p = float(2.0 * min((np.sum(ref_arr <= 0.0) + 1) / (ref_arr.size + 1),
                            (np.sum(ref_arr >= 0.0) + 1) / (ref_arr.size + 1)))
        self.assertAlmostEqual(vec["spearman"], float(spearmanr(x, y).statistic), places=12)
        self.assertAlmostEqual(vec["id_ci95"][0], float(lo), places=11)
        self.assertAlmostEqual(vec["id_ci95"][1], float(hi), places=11)
        self.assertAlmostEqual(vec["p_two_sided"], min(1.0, p), places=12)


class CampaignE6E7FixtureRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pt-e6e7-")
        root = Path(cls.tmp.name)
        _write_multiday_release(root / "release", n_people=32, cohorts=("2", "3", "4", "5"), seed=31)
        cls.receipt = C67.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completed_eye_free_and_aggregate_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(set(r["stages"]), set(C67.STAGE_NAMES))
        for stage in C67.STAGE_NAMES:
            self.assertEqual(r["stages"][stage]["status"], "computed", stage)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        # 32 Day-1 recordings + 16 Day-2 recordings (cohorts 2 & 3 only) = 48 total recordings
        self.assertEqual(r["extraction"]["counts"]["successful_recordings"], 48)
        self.assertEqual(r["coverage_audit"]["by_day"]["1"]["evaluable_sessions"], 32)
        self.assertEqual(r["coverage_audit"]["by_day"]["2"]["evaluable_sessions"], 16)
        self.assertEqual(set(r["coverage_audit"]["by_day"]["1"]["cohorts"]), {"2", "3", "4", "5"})
        self.assertEqual(set(r["coverage_audit"]["by_day"]["2"]["cohorts"]), {"2", "3"})
        # Privacy check: no participant code pattern anywhere in written outputs
        from physiotrust import cloud
        for name in (C67.REPORT, C67.COVERAGE):
            self.assertIsNone(cloud.CODE_PATTERN.search((self.out / name).read_text(encoding="utf-8")))
        self.assertEqual(len((self.out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()), 2)

    def test_e6_day1_loco_and_e7_decomposition(self):
        r = self.receipt
        loco = r["E6"]["E6b_day1_loco"]
        self.assertEqual(set(loco), {"2", "3", "4", "5"})
        # 8 participants per cohort -> all 4 cohorts scorable on Day-1!
        for c in ("2", "3", "4", "5"):
            self.assertEqual(loco[c]["status"], "scored", c)
            self.assertEqual(loco[c]["held_ids"], 8)
        # Check E7 interval-score identity: width + undercoverage_penalty == interval_score
        for day_key in ("day1", "day2"):
            e7d = r["E7"][day_key]
            self.assertEqual(e7d["status"], "computed")
            for k in ("1", "5"):
                for m in C67.MODALITIES:
                    arm = e7d["budgets"][k][m]["arms_90"]["personal"]
                    if arm["interval_score"] is not None:
                        self.assertAlmostEqual(arm["width"] + arm["undercoverage_penalty"], arm["interval_score"], places=9)

    def test_scorer_accepts_valid_fixture_and_refuses_corrupt_receipts(self):
        loaded = json.loads((self.out / C67.REPORT).read_text(encoding="utf-8"))
        dec = S67.score(loaded, allow_fixture=True)
        self.assertEqual(dec["status"], "scored", dec.get("problems"))
        self.assertEqual(dec["E6"]["day1_loco"]["scored_cohorts"], ["2", "3", "4", "5"])
        # Fixture never scores without --allow-fixture
        self.assertEqual(S67.score(loaded)["status"], "refused")
        # Non-zero eye violations refused
        bad = copy.deepcopy(loaded)
        bad["extraction"]["eye_access_violations"] = 1
        d_bad = S67.score(bad, allow_fixture=True)
        self.assertEqual(d_bad["status"], "refused")
        self.assertIn("eye_access_violations_not_zero", d_bad["problems"])
        # Provenance mismatch refused
        bad2 = copy.deepcopy(loaded)
        bad2["code_sha256"] = "0" * 64
        self.assertEqual(S67.score(bad2, allow_fixture=True)["status"], "refused")
        # Missing or negative recordings_without_violation_report refused
        bad3 = copy.deepcopy(loaded)
        bad3["extraction"]["recordings_without_violation_report"] = -1
        self.assertEqual(S67.score(bad3, allow_fixture=True)["status"], "refused")
        # Missing parallel stage refused
        bad4 = copy.deepcopy(loaded)
        bad4["stages"]["E6b_day1_loco"]["status"] = "time_budget_exceeded"
        d_bad4 = S67.score(bad4, allow_fixture=True)
        self.assertEqual(d_bad4["status"], "refused")
        self.assertIn("stage_not_computed:E6b_day1_loco", d_bad4["problems"])
        # Multi-cohort malformed E6b collects all cohort problems before refusing
        bad5 = copy.deepcopy(loaded)
        bad5["E6"]["E6b_day1_loco"]["2"]["held_ids"] = -1
        bad5["E6"]["E6b_day1_loco"]["3"]["held_ids"] = -2
        d_bad5 = S67.score(bad5, allow_fixture=True)
        self.assertEqual(d_bad5["status"], "refused")
        self.assertTrue(any(p.startswith("E6b/2:") for p in d_bad5["problems"]))
        self.assertTrue(any(p.startswith("E6b/3:") for p in d_bad5["problems"]))
        # Falsified E7 reading contradicting (mean, id_ci95, p_holm) is refused
        bad6 = copy.deepcopy(loaded)
        eeg1 = bad6["E7"]["day1"]["budgets"]["1"]["EEG"]
        eeg1["global_minus_personal_isc90"].update({"mean": -0.1, "id_ci95": [-0.5, 0.2], "p_holm": 0.80, "reading": "confirmed_exposed"})
        d_bad6 = S67.score(bad6, allow_fixture=True)
        self.assertEqual(d_bad6["status"], "refused")
        self.assertIn("E7/day1/1/EEG:gain_reading_mismatch", d_bad6["problems"])
        # Out-of-range usable_support_rate or negative heteroscedasticity is refused
        bad7 = copy.deepcopy(loaded)
        bad7["E7"]["day1"]["budgets"]["1"]["ECG"]["usable_support_rate"] = 1.5
        bad7["E7"]["day1"]["budgets"]["1"]["ECG"]["error_heteroscedasticity_iqr_over_median"] = -0.1
        d_bad7 = S67.score(bad7, allow_fixture=True)
        self.assertEqual(d_bad7["status"], "refused")
        self.assertIn("bad_number:usable_support_rate", d_bad7["problems"])
        self.assertIn("bad_number:error_heteroscedasticity_iqr_over_median", d_bad7["problems"])


if __name__ == "__main__":
    unittest.main()
