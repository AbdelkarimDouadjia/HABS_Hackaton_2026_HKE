"""Regression checks for the full-data study's input and deadline safeguards."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import calibration, full_data, ratings
from .extract import QUALITY, RATINGS, release_rows


class FullDataTests(unittest.TestCase):
    def test_roles_require_exact_digest_and_distinct_membership(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "roles.json"
            file.write_bytes(json.dumps({"candidate_ids": ["P0001", "P0002"]}).encode())
            expected = sha256(file.read_bytes()).hexdigest()
            self.assertEqual(full_data.load_roles(file, expected_sha=expected, expected_count=2), {"P0001", "P0002"})
            with self.assertRaisesRegex(ValueError, "digest"):
                full_data.load_roles(file, expected_sha="0" * 64, expected_count=2)
            file.write_bytes(json.dumps({"candidate_ids": ["P0001", "P0001"]}).encode())
            with self.assertRaisesRegex(ValueError, "membership"):
                full_data.load_roles(file, expected_sha=sha256(file.read_bytes()).hexdigest(), expected_count=2)

    def test_reserved_rows_are_excluded_before_ratings_are_parsed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "markers.csv").write_text("Start Marker,End Marker,Emotion or task\n1,2,neutral\n")
            (root / "labels_train.csv").write_text(
                "participant_id,day,start_marker,end_marker,video,video_theme,cohort,rating_arousal,rating_valence,final_emotion_label\n"
                "P0001,2,1,2,held.mp4,themeA,C1,BOGUS,BOGUS,never-read\n"
                "P0002,4,1,2,allowed.mp4,themeB,C2,5,4,neutral\n"
                "P0003,1,1,2,masked.mp4,themeC,TESTSUBJECT,TESTSUBJECT,TESTSUBJECT,TESTSUBJECT\n"
            )
            rows, counts = release_rows(root, {"P0001"})
            self.assertEqual([(x["participant_id"], x["day"]) for x in rows], [("P0002", 4)])
            self.assertEqual(counts["reserved_label_rows_excluded"], 1)
            self.assertEqual(counts["masked_recorded_ids"], 1)
            self.assertEqual(counts.get("invalid_labels_or_day_marker", 0), 0)

    def test_pre_video_prediction_ignores_later_query_fields(self):
        rng = np.random.default_rng(51)
        n = 42
        fit = pd.DataFrame({"participant_id": ["P0001"]*21+["P0002"]*21, "cohort": "C1",
                            "day": 2, "order": np.arange(n), "exposure": 1, "category": "neutral",
                            "video": "one.mp4", "theme": "t1", "duration": 10.0}, index=np.arange(n))
        for feature in calibration.OUTCOMES:
            fit[feature] = rng.normal(size=n)
        q = fit.iloc[:3].copy()
        first, _, _ = calibration.common(fit, q, {"ridge_alpha":20}, "pre_video", False)
        for key in ("duration", *QUALITY, *RATINGS, *calibration.OUTCOMES):
            q[key] = -999.
        second, _, _ = calibration.common(fit, q, {"ridge_alpha":20}, "pre_video", False)
        np.testing.assert_array_equal(first, second)

    def test_context_ablations_keep_ratings_out_and_shared_quality_in(self):
        sets = ratings.predictor_sets(full_data=True)
        qq = set(sets["context_plus_quality"][0])
        self.assertTrue(set(QUALITY) <= qq)
        for key in ("context_plus_quality_plus_sensors","context_plus_quality_plus_EEG",
                    "context_plus_quality_plus_peripheral"):
            self.assertLess(qq, set(sets[key][0]))
        for key in ("context_plus_EEG", "context_plus_peripheral"):
            self.assertFalse(set(QUALITY)&set(sets[key][0]))
        for numeric, categorical in sets.values():
            self.assertFalse(set(RATINGS)&(set(numeric)|set(categorical)))

    def test_single_timeout_preserves_other_records_and_continues(self):
        now = [0.]
        def clock():
            return now[0]
        def pause(seconds):
            now[0] += seconds
        class Job:
            def __init__(self, rec):
                self.rec=rec
            def ready(self):
                return self.rec.bdf.name != "slow"
            def get(self):
                return [self.rec.bdf.name], {"successful_recordings": 1}, 0.1
        class Pool:
            def __init__(self, workers):
                self.closed=False
            def apply_async(self, measure, args):
                return Job(args[0])
            def terminate(self):
                self.closed=True
            def join(self):
                if not self.closed:
                    raise AssertionError("Pool should be closed before join")
        root=Path("root")
        tasks=[SimpleNamespace(dataset=root,bdf=root/name) for name in ("slow","one","two","three")]
        with patch.dict(full_data.PLAN,{"record_seconds":.21,"progress_seconds":.12}):
            results, counts, _, remain = full_data.run_extraction(
                tasks,{},2,1.,lambda *_:None,lambda *_:None,pool_factory=Pool,clock=clock,pause=pause)
        self.assertEqual(results, ["one","two","three"])
        self.assertEqual(counts["attempted_recordings"],4)
        self.assertEqual(counts["successful_recordings"],3)
        self.assertEqual(counts["timed_out_recordings"],1)
        self.assertEqual(counts["unattempted_recordings"],0)
        self.assertEqual(remain,sha256(b"slow\n").hexdigest())
