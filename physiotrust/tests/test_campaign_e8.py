"""Synthetic tests for Campaign E8 (cross-day calibration survival) and its fail-closed scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import copy
import csv
import json
import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e8 as C8
from physiotrust import engine as E
from physiotrust import score_e8 as S8
from physiotrust import synthetic_raw as SR

warnings.simplefilter("ignore")


def write_release(root: Path, n_people: int = 40, seed: int = 41) -> Path:
    """Synthetic raw release: cohort 2 has Days 1-2, cohort 3 has Days 1-3 (the E8 transitions T2 and T3)."""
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
        code = f"P{9301 + i}"
        cohort = ("2", "3")[i % 2]
        days = (1, 2) if cohort == "2" else (1, 2, 3)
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


class UnitRules(unittest.TestCase):
    def test_manifest_covers_protocol_and_is_posix_sorted(self):
        m = C8.code_manifest()
        self.assertIn("FREEZE_E8.md", m["files"])
        self.assertIn("campaign_e8.py", m["files"])
        self.assertIn("score_e8.py", m["files"])
        self.assertTrue(all("\\" not in k for k in m["files"]))

    def test_coefficients_fall_back_with_too_few_sessions(self):
        recs = [{"R": np.ones((3, C8.J)), "p": np.ones(C8.J), "rest": np.ones(C8.J)} for _ in range(C8.MIN_COEF_SESSIONS - 1)]
        c = C8.coefficients(recs)
        np.testing.assert_array_equal(c["beta"], 0)
        np.testing.assert_array_equal(c["a"], 1)
        np.testing.assert_array_equal(c["b"], 0)

    def test_coefficients_recover_a_known_rule(self):
        rng = np.random.default_rng(3)
        recs = []
        for _ in range(60):
            p, rest = rng.normal(0, 1, C8.J), rng.normal(0, 1, C8.J)
            y = 0.8 * rest + 0.3 * p
            recs.append({"R": np.tile(y, (4, 1)), "p": p, "rest": rest})
        c = C8.coefficients(recs)
        np.testing.assert_allclose(c["a"], 0.8, atol=1e-9)
        np.testing.assert_allclose(c["b"], 0.3, atol=1e-9)

    def test_donors_never_use_the_same_person(self):
        recs = [{"pid": f"x{i}", "fold": i % 2, "transition": "T2", "p": np.full(C8.J, float(i))} for i in range(6)]
        d = C8.donors(recs)
        for r, dp in zip(recs, d):
            self.assertFalse(np.array_equal(r["p"], dp))

    def test_labels(self):
        pos = {"mean": 0.1, "id_ci95": [0.01, 0.2]}
        neg = {"mean": -0.1, "id_ci95": [-0.2, -0.01]}
        mid = {"mean": 0.01, "id_ci95": [-0.02, 0.04]}
        self.assertEqual(C8.label_h(pos, pos), "earlier_visit_improves_cold_start")
        self.assertEqual(C8.label_h(pos, mid), "improvement_not_person_specific")
        self.assertEqual(C8.label_h(neg, pos), "earlier_visit_worsens_cold_start")
        self.assertEqual(C8.label_h(mid, pos), "not_resolved")
        self.assertEqual(C8.label_h({"mean": None}, pos), "insufficient_data")
        self.assertEqual(C8.label_h4(pos, 0.9, 0.8), "earlier_visit_intervals_help")
        self.assertEqual(C8.label_h4(pos, 0.84, 0.8), "not_resolved")
        self.assertEqual(S8._label(pos, mid), C8.label_h(pos, mid))
        self.assertEqual(S8._label_h4(pos, 0.9, 0.74), C8.label_h4(pos, 0.9, 0.74))

    def test_ratio_drops_nonpositive_denominators(self):
        num = np.linspace(0.0, 0.2, 20)
        den = np.full(20, 0.4)
        r = C8.ratio(num, den, 1)
        self.assertAlmostEqual(r["estimate"], float(num.mean() / den.mean()))
        self.assertEqual(r["dropped_draws"], 0)


class FixtureRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pt-e8-")
        root = Path(cls.tmp.name)
        write_release(root / "release")
        cls.receipt = C8.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"
        # Serial reference: extract the same release again and run the in-process aggregation path.
        import time
        from physiotrust import cloud
        from physiotrust.raw import extract as X, full_data as F
        recs, _, _ = X.inventory(root / "release", frozenset(), prospective=True)
        results, _, _, _ = F.run_extraction(recs, cloud.config(), 2, time.monotonic() + 3600, cloud.measure,
                                            lambda *a: None)
        cls.serial = C8.analyse(X.frame_from(results))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completed_eye_free_aggregate_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r["E8"]["status"], "computed")
        for name in ("T2", "T3"):
            node = r["E8"][name]
            self.assertEqual(node["status"], "computed", node)
            self.assertGreaterEqual(node["ids"], C8.MIN_IDS)
            self.assertEqual(set(node["mae"]) >= {"POP", "REST_0", "REST_5", "COMB_0", "COMB_5", "PREV", "PREV_RAW",
                                                  "DONOR_0", "DONOR_5"}, True)
        self.assertEqual(r["E8"]["T3"]["source_days"]["2"], r["E8"]["T3"]["sessions"])
        self.assertEqual(set(r["stages"]), set(C8.STAGE_NAMES))
        self.assertTrue(all(n > 0 for n in r["E8"]["inner_records_by_fold"]))
        for name in ("T2", "T3"):
            for c in r["E8"][name]["by_cohort"].values():
                self.assertTrue(c.get("suppressed") or c["ids"] >= C8.MIN_CELL)

    def test_serial_reference_matches_parallel_stages(self):
        # analyse() runs the four folds in-process; the job ran them as spawned stages. Same numbers.
        for name in ("T2", "T3"):
            self.assertEqual(self.serial[name]["mae"], self.receipt["E8"][name]["mae"])
            self.assertEqual(self.serial[name]["H1_cold_start"], self.receipt["E8"][name]["H1_cold_start"])
            self.assertEqual(self.serial[name]["H4_cold_start_intervals"],
                             self.receipt["E8"][name]["H4_cold_start_intervals"])
        for f in self.out.iterdir():
            self.assertIsNone(re.search(r"\bP[0-9]+\b", f.read_text(encoding="utf-8")), f.name)
        sums = (self.out / "SHA256SUMS.txt").read_text(encoding="utf-8")
        self.assertIn(C8.REPORT, sums)

    def test_arm_algebra(self):
        # With a=1, b=0 the combined prior is today's rest prior, so COMB_k equals REST_k exactly and
        # the donor arm equals it too; PREV with beta=0 equals POP.
        rng = np.random.default_rng(5)
        sup = pd.DataFrame({"order": [1, 2, 3, 4, 5]}, index=[10, 11, 12, 13, 14])
        sres = pd.DataFrame(rng.normal(0, 1, (5, C8.J)), index=sup.index, columns=E.TARGETS)
        rules = [("laplace", 1.0)] * C8.J
        rec = {"R": rng.normal(0, 1, (6, C8.J)), "support": sup, "support_residual": sres, "rules": rules,
               "rest": rng.normal(0, 0.3, C8.J), "p": rng.normal(0, 0.5, C8.J)}
        coef = {"beta": np.zeros(C8.J), "a": np.ones(C8.J), "b": np.zeros(C8.J)}
        e = C8.arm_errors(rec, coef, rng.normal(0, 0.5, C8.J))
        for k in C8.KS:
            np.testing.assert_array_equal(e[f"COMB_{k}"], e[f"REST_{k}"])
        np.testing.assert_array_equal(e["DONOR_0"], e["REST_0"])
        np.testing.assert_array_equal(e["PREV"], e["POP"])

    def test_scorer_accepts_fixture_only_when_allowed_and_refuses_tampering(self):
        d = S8.score(self.receipt, allow_fixture=True)
        self.assertEqual(d["status"], "scored", d)
        self.assertEqual(d["primary"]["transition"], "T2")
        self.assertEqual(S8.score(self.receipt)["status"], "refused")
        bad = copy.deepcopy(self.receipt)
        bad["E8"]["T2"]["H1_cold_start"]["label"] = "earlier_visit_improves_cold_start" \
            if bad["E8"]["T2"]["H1_cold_start"]["label"] != "earlier_visit_improves_cold_start" else "not_resolved"
        self.assertIn("T2/H1:stored_label_mismatch", S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["extraction"]["eye_access_violations"] = 1
        self.assertIn("eye_access_violations_not_zero", S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["code_sha256"] = "0" * 64
        self.assertIn("provenance_mismatch:code_sha256", S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["protocol_sha256"] = "1" * 64
        self.assertIn("provenance_mismatch:protocol_sha256", S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["E8"]["T3"] = {"status": "insufficient_data", "ids": 30}
        self.assertIn("T3:insufficient_data_with_30_ids", S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["E8"]["T2"]["H1_cold_start"]["rest0_minus_comb0"]["mean"] = 99.0
        self.assertIn("H1_cold_start/rest0_minus_comb0:mean_outside_interval",
                      S8.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["job_status"] = "partial_stages"
        self.assertIn("job_not_completed", S8.score(bad, allow_fixture=True)["problems"])


class CalibratorDays(unittest.TestCase):
    def test_wrapper_forces_all_days_even_when_caller_says_false(self):
        rows = []
        for day in (1, 2, 3):
            for order in range(1, 15):
                row = {"participant_id": "x", "day": day, "order": order, "cohort": "3", "exposure": 1,
                       "video": f"v{order}", "start_s": order * 10.0, "end_s": order * 10.0 + 5}
                row.update({t: 0.1 for t in E.TARGETS})
                rows.append(row)
        frame = pd.DataFrame(rows)
        stim = pd.Series(True, index=frame.index)
        got = {int(q.day.iloc[0]) for _, q in C8.all_day_sessions(frame, stim, stim, True, all_days=False)}
        self.assertEqual(got, {1, 2, 3})

    def test_population_passes_the_all_day_wrapper(self):
        import inspect
        self.assertIn("sessions_fn=all_day_sessions", inspect.getsource(C8.E8Population.__init__))

    def test_folds_use_the_frozen_seed(self):
        self.assertEqual(C8.SEED, 301126)

    def test_scorer_pins_the_amended_protocol(self):
        import hashlib
        raw = (Path(C8.__file__).parent / "FREEZE_E8.md").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), S8.PINNED_PROTOCOL_SHA256)

    def test_rank_deficient_rest_column_keeps_the_profile_term(self):
        rng = np.random.default_rng(9)
        recs = []
        for _ in range(40):
            p = rng.normal(0, 1, C8.J)
            recs.append({"R": np.tile(0.4 * p, (3, 1)), "p": p, "rest": np.zeros(C8.J)})
        c = C8.coefficients(recs)
        np.testing.assert_allclose(c["b"], 0.4, atol=1e-9)
        np.testing.assert_array_equal(c["rank_deficient"], 1)


class Aggregation(unittest.TestCase):
    def _folds(self):
        rng = np.random.default_rng(11)
        recs = []
        for i in range(12):
            mae = {arm: float(1 + rng.normal(0, 0.05)) for arm in C8.ARMS}
            mod = {arm: {m: float(1 + rng.normal(0, 0.05)) for m in ("EEG", "ECG", "EDA", "Respiration")} for arm in C8.ARMS}
            if i % 3 == 0:  # a session with no EDA at all: JSON null after the stage round trip
                for arm in C8.ARMS:
                    mod[arm]["EDA"] = None
            iv = {f"{a}_{l}": {"coverage": 0.9, "interval_score": float(5 + rng.normal(0, 0.1))}
                  for a in ("global", "earlier") for l in (80, 90)}
            recs.append({"transition": "T2", "cohort": "2", "source_day": 1, "queries": 5, "key_digest": f"{i:064x}",
                         "seen_on_source_share": 0.0, "donor_profile_usable": True, "profile_usable": 1.0,
                         "mae": mae, "mae_by_modality": mod, "intervals": iv})
        audit = C8._new_audit()
        return [{"fold": 0, "records": recs, "audit": audit, "caps": 0, "nonfinite_multipliers": 0, "inner_records": 9,
                 "coef": {"beta": [0.0] * C8.J, "a": [1.0] * C8.J, "b": [0.0] * C8.J, "sessions": [20] * C8.J,
                          "rank_deficient": [0] * C8.J}}]

    def test_null_modality_values_do_not_crash(self):
        out = C8.summarize(json.loads(json.dumps(self._folds())))
        self.assertEqual(out["T2"]["status"], "computed")
        self.assertTrue(np.isfinite(out["T2"]["mae_by_modality"]["POP"]["EDA"]))
        self.assertEqual(out["T3"]["status"], "insufficient_data")

    def test_infinite_half_width_is_excluded_not_covered(self):
        err = np.array([[0.5, 0.5], [0.1, 0.2]])
        half = np.array([[np.inf, 1.0], [np.inf, 1.0]])
        stats = C8._interval_stats(np.pad(err, ((0, 0), (0, C8.J - 2)), constant_values=np.nan),
                                   np.pad(half, ((0, 0), (0, C8.J - 2)), constant_values=np.nan), 0.1)
        self.assertTrue(all(v is None or np.isfinite(v) for v in stats))


class LeakageGuard(unittest.TestCase):
    def test_residualize_refuses_overlap(self):
        pop = C8.E8Population.__new__(C8.E8Population)
        pop.pool = pd.DataFrame({"participant_id": ["a", "b"]})
        with self.assertRaises(E.EngineError):
            pop.residualize(pd.DataFrame({"participant_id": ["b"]}))


if __name__ == "__main__":
    unittest.main()
