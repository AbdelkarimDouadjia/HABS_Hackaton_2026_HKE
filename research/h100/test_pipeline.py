import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import calibration, ratings
from .extract import FEATURES, MODALITIES, QUALITY, RATINGS, release_rows, segment_window
from .runner import capacity, clean_write, extraction_coverage, measure, measure_all, paired_prefix, protocol


def synthetic():
    rng = np.random.default_rng(301121)
    rows = []
    rating = {"rating_arousal": 4., "rating_valence": 6.}
    for i in range(24):
        for day in [1, 2]:
            for k in range(19):
                clip = "clip-" + str(k + (day - 1) * 19)
                values = dict(zip(FEATURES, rng.normal(loc=i / 10, scale=.2, size=len(FEATURES))))
                rows.append({"participant_id": f"fixture-{i}", "video": clip, "theme": "theme-" + str(k % 5),
                             "cohort": "fixture", "day": day, "start_s": 12. * k, "end_s": 12. * k + 10,
                             "duration": 10., "order": k + 1, "exposure": 1, "category": "fixture-context",
                             **rating, **values, **dict.fromkeys(QUALITY, .8)})
    return pd.DataFrame(rows)


class TestInput(unittest.TestCase):
    def test_timing_and_minimum_window(self):
        c = protocol()
        self.assertEqual(segment_window(1., 9., 1.001, 1000, 25000, c)[0], (1000, 8950))
        self.assertIsNone(segment_window(1., 9., 1.003, 1000, 25000, c)[0])
        self.assertIsNone(segment_window(1., 6., 1., 1000, 25000, c)[0])

    def test_masked_id_cannot_enter_even_with_numeric_row(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            names = ["cohort","participant_id","day","video","start_marker","end_marker","video_theme",
                     "final_emotion_label","rating_arousal","rating_valence"]
            rows = [["1","P1","1.0","x.mp4",1,2,"theme","ignored",3,7],
                    ["1","P2","2.0","x.mp4",1,2,"theme","ignored",3,7],
                    ["TESTSUBJECT","P2","3.0","x.mp4",1,2,"theme","TESTSUBJECT","TESTSUBJECT","TESTSUBJECT"]]
            with (root / "labels_train.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(names)
                writer.writerows(rows)
            (root / "markers.csv").write_text("Emotion or task,Start Marker,End Marker\nassignment,1,2\n")
            eligible, counts = release_rows(root)
            self.assertEqual([x["participant_id"] for x in eligible], ["P1"])
            self.assertEqual(eligible[0]["category"], "assignment")
            self.assertEqual(counts["excluded_mixed_masked_id_rows"], 1)

    def test_output_boundary(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            src = root / "src"
            src.mkdir()
            with self.assertRaises(ValueError):
                capacity(src, src / "out", False)
            with self.assertRaises(ValueError):
                capacity(src, root / "remote-output", True)
            out = root / "safe"
            capacity(src, out, False)
            clean_write(out / "report.json", {"only_counts": np.int64(2)})
            self.assertEqual(json.loads((out / "report.json").read_text()), {"only_counts": 2})


class TestModels(unittest.TestCase):
    def test_crossed_holdout_and_ambiguous_clip_rejection(self):
        data = synthetic()
        data.loc[0, "theme"] = "conflicting-theme"
        crossed = list(ratings.eval_populations(data, protocol()))[-1]
        _, train, test, excluded = crossed
        self.assertGreater(excluded, 1)
        self.assertGreater(len(test), 20)
        self.assertFalse(set(train.participant_id) & set(test.participant_id))
        self.assertFalse(set(train.theme) & set(test.theme))
        self.assertFalse(set(train.video) & set(test.video))

    def test_target_exclusion_and_same_video_wrong_id(self):
        with self.assertRaises(AssertionError):
            ratings.columns(["rating_arousal"], [])
        before = synthetic()
        shuffled = ratings.shuffled(before, 301)
        self.assertEqual(len(shuffled), len(before))
        np.testing.assert_array_equal(before.loc[shuffled.index, "rating_valence"], shuffled.rating_valence)
        for _, group in shuffled.groupby("video"):
            np.testing.assert_array_equal(np.sort(before.loc[group.index, FEATURES[0]]), np.sort(group[FEATURES[0]]))
            self.assertTrue((before.loc[group.index, FEATURES[0]].to_numpy() != group[FEATURES[0]].to_numpy()).all())

    def test_nested_predictors_hold_context_and_quality_fixed(self):
        sets = ratings.predictor_sets()
        context = set(ratings.CONTEXT_NUMERIC)
        q, sensors = set(QUALITY), set(FEATURES)
        self.assertEqual(set(sets["stimulus_context"][0]), context)
        self.assertEqual(set(sets["context_plus_quality"][0]), context | q)
        self.assertEqual(set(sets["context_plus_sensors"][0]), context | sensors)
        full = "context_plus_quality_plus_sensors"
        self.assertEqual(set(sets[full][0]), context | q | sensors)
        self.assertEqual(sets[full], sets["quality_gated_context_plus_quality_plus_sensors"])
        self.assertEqual(set(sets["context_plus_quality_plus_EEG"][0]), context | q | set(MODALITIES["EEG"]))
        self.assertEqual(sets["context_plus_quality_plus_peripheral"], sets["no_EEG"])
        self.assertEqual(set(sets["context_plus_quality_plus_peripheral"][0]),
                         context | q | (sensors - set(MODALITIES["EEG"])))
        for name, cols in MODALITIES.items():
            self.assertEqual(set(sets[f"no_{name}"][0]), context | q | (sensors - set(cols)))
            self.assertEqual(sets[f"no_{name}"][1], sets[full][1])
        for numeric, categorical in sets.values():
            self.assertFalse(set(numeric + categorical) & set(RATINGS))
        f = synthetic()
        training, test = f.iloc[:400], f.iloc[400:]
        a, b = ratings.gated(training, test)
        self.assertTrue(a[QUALITY].equals(training[QUALITY]) and b[QUALITY].equals(test[QUALITY]))
        self.assertTrue(a.index.equals(training.index) and b.index.equals(test.index))
        cfg = protocol() | {"bootstrap_draws": 12, "run_nonlinear": False}
        with (patch.object(ratings, "eval_populations", return_value=[("fixture", training, test, 0)]),
              patch.object(ratings, "shuffled", side_effect=lambda rows, seed: rows.iloc[:0]),
              patch.object(ratings, "fit_predict", side_effect=lambda train, query, target, numeric, cat, cfg:
                           np.full(len(query), 4. if set(numeric) == context | q | sensors else 5.))):
            scored = ratings.evaluate(f, cfg)["fixture"]
        self.assertEqual(scored["rating_arousal"]["paired_incremental_physiology"]["gain"], 1.)
        self.assertEqual(scored["query_key_sha256"], ratings.grid_digest(test))

    def test_held_theme_slots_stay_empty_and_keep_the_original_boundary(self):
        f = synthetic()
        current = f.index[(f.participant_id == "fixture-0") & (f.day == 2)]
        f.loc[current, "theme"] = "seen"
        f.loc[current[[0, 9, 11, 15]], "theme"] = "held"
        f.loc[current[4], "video"] = f.loc[current[2], "video"]
        f.loc[current[5], "theme"] = ""
        allowed_clips = set(f.video) - {f.loc[current[8], "video"]}
        f.loc[current[16], ["theme", "video"]] = ["held", f.loc[current[0], "video"]]
        eligible = f.video.isin(allowed_clips) & f.theme.eq("seen")
        roles = calibration.support_and_queries(f, 10, eligible, {"held"}, allowed_clips)
        slots, old, queries = roles["fixture-0"]
        self.assertEqual(slots.index.tolist(), current[:10].tolist())
        self.assertEqual(slots.index[~slots.support_eligible].tolist(), current[[0, 4, 5, 8, 9]].tolist())
        self.assertNotIn(current[10], slots.index)
        self.assertEqual(queries.index.tolist(), current[[11, 15]].tolist())
        self.assertGreaterEqual(queries.start_s.min(), f.loc[current[9], "end_s"])
        self.assertTrue(set(slots.index) & set(queries.index) == set())
        self.assertTrue(set(old.index) & set(queries.index) == set())
        training = f[(f.participant_id != "fixture-0") & ~f.video.isin(queries.video)]
        self.assertTrue(set(training.index).isdisjoint(set(slots.index) | set(queries.index)))
        self.assertTrue(set(training.video).isdisjoint(queries.video))

    def test_missing_coordinates_and_zero_support_fallback(self):
        f = synthetic().iloc[:3].copy()
        f["support_eligible"] = [True, True, False]
        residuals = pd.DataFrame(np.nan, index=f.index, columns=calibration.OUTCOMES)
        residuals.iloc[0, :2] = [2, 3]
        residuals.iloc[1, 0] = 5
        residuals.iloc[2, :] = 100
        shift, quality, n = calibration.correction(f, residuals, True)
        np.testing.assert_array_equal(n[:3], [2, 1, 0])
        np.testing.assert_array_equal(shift[:3], [1., .5, 0.])
        self.assertEqual(quality[2], 0)
        shift, _, n = calibration.correction(f, residuals, False)
        self.assertFalse(n.any() or shift.any())

    def test_reused_id_from_another_cohort_is_not_a_prior_day(self):
        frame = synthetic()
        first = frame.participant_id.eq("fixture-0")
        frame.loc[first & frame.day.eq(1), "cohort"] = "other-cohort"
        roles = calibration.support_and_queries(frame, 10)
        self.assertEqual(len(roles["fixture-0"][0]), 10)
        self.assertTrue(roles["fixture-0"][1].empty)
        self.assertEqual(len(roles["fixture-1"][1]), 10)

    def test_chronology_zero_and_budget_coverage(self):
        f = synthetic()
        f.loc[19, calibration.OUTCOMES] = np.nan
        roles = calibration.support_and_queries(f, 10)
        early, prior, later = roles["fixture-0"]
        self.assertEqual(len(early), 10)
        self.assertIn(19, early.index, "Never refill the assigned missing trial with a query")
        self.assertGreaterEqual(later.start_s.min(), early.end_s.max())
        self.assertTrue(set(early.video).isdisjoint(later.video))
        self.assertEqual(len(prior), 10)
        c = protocol()
        c["bootstrap_draws"] = 25
        train = f[f.participant_id.map(lambda x: int(x.rsplit("-", 1)[1]) < 12)].dropna(subset=calibration.OUTCOMES)
        held = f.loc[~f.participant_id.isin(train.participant_id)]
        result = calibration.paired_predictions(held, train, c, "observed_context_and_quality")
        self.assertEqual(result["status"], "evaluated")
        nrows = {p["main"]["rows"] for p in result["budgets"].values()}
        self.assertEqual(nrows, {108})
        zero = result["budgets"]["0"]["main"]["outcomes"]["overall"]
        self.assertEqual(zero["full"]["normalized_mae"], zero["common"]["normalized_mae"])
        self.assertEqual(zero["reliability_weighted"]["vs_common"]["gain"], 0)
        no_support = result["budgets"]["0"]["matched_wrong_id_control"]
        self.assertEqual(no_support["rows"], 0)
        same_count = result["budgets"]["10"]["matched_wrong_id_control"]
        self.assertEqual(same_count["status"], "evaluated")
        self.assertGreaterEqual(same_count["recorded_ids"], c["minimum_eval_ids"])
        self.assertIn("id_interval_95", same_count["paired_gain_frozen_vs_wrong_id"])


class TestExtractionCompletion(unittest.TestCase):
    def test_measure_partitions_extracted_failed_and_zero(self):
        with patch("research.h100.runner.extract", side_effect=[
                ([{"ok": 1}], {"aligned_windows": 1}, 1.), ([], {}, 1.), OSError("private path")]):
            _, success, _ = measure(None, {})
            _, zero, _ = measure(None, {})
            _, failed, _ = measure(None, {})
        self.assertEqual(success["successful_recordings"], 1)
        self.assertEqual(zero["zero_aligned_recordings"], 1)
        self.assertEqual(failed, {"failed_recordings": 1, "error_OSError": 1})
        report = extraction_coverage(success | zero | failed | {"successful_recordings": 1,
                                      "zero_aligned_recordings": 1, "attempted_recordings": 3}, 3, 4, 5)
        self.assertTrue(report["all_selected_tasks_resolved"])
        self.assertFalse(report["all_selected_recordings_successful"])
        self.assertFalse(report["all_eligible_sessions_successful"])

    def test_timeout_retains_finished_rows_and_distinguishes_unattempted(self):
        class Future:
            def __init__(self, item):
                self.item = item

            def ready(self):
                return self.item == "done"

            def get(self):
                return [{"ok": 1}], {"successful_recordings": 1}, 0.

        class Pool:
            terminated = False
            def apply_async(self, callback, args):
                return Future(args[0])

            def terminate(self):
                self.terminated = True

            def join(self):
                pass

        pool = Pool()
        now = [0.]
        def pause(seconds):
            now[0] += seconds
        rows, counts, times = measure_all(["done", "slow", "slow", "later"], {}, 2, 1.,
                                          pool_factory=lambda workers: pool, clock=lambda: now[0], pause=pause)
        report = extraction_coverage(counts, 4, 4, 5)
        self.assertEqual(rows, [{"ok": 1}])
        self.assertEqual(len(times), 1)
        self.assertEqual(report["attempted_recordings"], 3)
        self.assertEqual(report["timed_out_recordings"], 2)
        self.assertEqual(report["unattempted_recordings"], 1)
        self.assertFalse(report["all_selected_tasks_resolved"])
        self.assertTrue(pool.terminated)

    def test_mounted_prefix_keeps_pairs_ahead_of_singles(self):
        from .extract import Recording
        inputs = [Recording(Path("."), Path(f"{pid}-{day}"), Path("."), [
            {"participant_id": pid, "day": day, "cohort": cohort}])
            for pid, cohort, days in [("p1", "a", (1, 2)), ("p2", "b", (1, 2)),
                                      ("p3", "b", (1,)), ("p4", "a", (1, 3))]
            for day in days]
        prefix = paired_prefix(inputs, 7, 6)
        self.assertEqual({(r.trials[0]["participant_id"], r.trials[0]["day"]) for r in prefix[:4]},
                         {("p1", 1), ("p1", 2), ("p2", 1), ("p2", 2)})
        self.assertEqual(len({r.bdf for r in prefix}), 6)


if __name__ == "__main__":
    unittest.main()
