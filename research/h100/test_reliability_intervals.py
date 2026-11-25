"""Tests for the pre-query reliability stages (RELIABILITY_INTERVALS_FREEZE.md)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import calibration as cal, reliability_intervals as ri, runner, score_reliability, session_models as sm
from .runner import protocol
from .test_cross_day_rest import fixture

CFG = protocol() | sm.protocol()


class Helpers(unittest.TestCase):
    def test_cluster_quantile(self):
        self.assertEqual(ri.cluster_quantile([np.array([1.]), np.array([2.]), np.array([3.]), np.array([4.])], .8), (4.0, False))
        self.assertEqual(ri.cluster_quantile([np.array([1.]), np.array([2.])], .9), (2.0, True))
        self.assertEqual(ri.cluster_quantile([np.array([1., 1., 1., 1.]), np.array([10.])], .3)[0], 1.0)
        self.assertEqual(ri.cluster_quantile([np.array([1., 1., 1., 1.]), np.array([10.])], .5)[0], 10.0)

    def test_ties_random_and_oracle_bounds(self):
        rng = np.random.default_rng(0)
        loss, l10 = rng.random(20) + 1, rng.random(20) + .9
        const = np.zeros(20)
        self.assertAlmostEqual(ri.aurc(const, loss), loss.mean(), places=12)
        self.assertAlmostEqual(ri.risk_at(const, loss, .5), loss.mean(), places=12)
        self.assertAlmostEqual(ri.acquisition_value(const, loss, l10, .5), 0.0, places=12)
        self.assertLessEqual(ri.aurc(loss, loss), ri.aurc(rng.random(20), loss) + 1e-12)
        oracle = ri.acquisition_value(loss - l10, loss, l10, .5)
        for _ in range(20):
            self.assertLessEqual(ri.acquisition_value(rng.random(20), loss, l10, .5), oracle + 1e-12)
        self.assertTrue((ri.derange(5) != np.arange(5)).all())

    def test_finite_sanitizer(self):
        self.assertEqual(ri._finite({"a": [np.float64("nan"), 1.0], "b": np.int64(2)}), {"a": [None, 1.0], "b": 2})

    def test_stages_are_appended_and_ungated(self):
        src = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertIn('"track_a", "prior_rating", *RELIABILITY_STAGES', src)
        self.assertLess(src.index('("track_a", 340)]'), src.index("phases = phases + [(name, RELIABILITY_STAGE_SECONDS)"))


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = fixture()

    def test_m18_parity_with_evaluate_folds(self):
        f = self.frame
        train_stim, query_stim = sm.permitted(f, "held_id", CFG)
        outer = sm.folds(f, CFG["outer_folds"], "session-outer", CFG["seed"])
        with threadpool_limits(limits=1):
            held = sum(ri.run_folds(f, outer, train_stim, query_stim, CFG, True, "held_id").values(), [])
            batches, _, _ = sm.evaluate_folds(f.copy(), CFG, "held_id", "pre_video", True)
        j = sm.ARMS.index("M18")
        for k in ri.BUDGETS:
            ref = {ix: e[i, j] for meta, e in batches[k] for i, ix in enumerate(meta.index)}
            got = {ix: r["err"][k][i] for r in held for i, ix in enumerate(r["index"])}
            self.assertEqual(set(ref), set(got))
            for ix in ref:
                np.testing.assert_array_equal(ref[ix], got[ix])

    def test_held_query_outcomes_never_reach_support_diagnostics(self):
        f = self.frame
        train_stim, query_stim = sm.permitted(f, "held_id", CFG)
        outer = sm.folds(f, CFG["outer_folds"], "session-outer", CFG["seed"])
        g = f.copy()
        g.loc[f.order.gt(10) & outer.eq(0), cal.OUTCOMES] += 7.0
        with threadpool_limits(limits=1):
            a = ri.run_folds(f, outer, train_stim, query_stim, CFG, True)[0]
            b = ri.run_folds(g, outer, train_stim, query_stim, CFG, True)[0]
        self.assertEqual(len(a), len(b))
        for ra, rb in zip(a, b):
            np.testing.assert_array_equal(ra["loo"], rb["loo"])
            np.testing.assert_array_equal(ra["raw"], rb["raw"])

    def test_stage_writes_strict_json_and_matches_session_m18(self):
        with tempfile.TemporaryDirectory() as d, threadpool_limits(limits=1):
            path = Path(d) / "r.json"
            runner.write_track(runner.RELIABILITY_STAGES[0], self.frame, CFG, path)
            node = json.loads(path.read_text(encoding="utf-8"))["reliability"]
            twin = {}
            runner.write_track("session/pre_video/held_id/available", self.frame, CFG, Path(d) / "s.json")
            twin = json.loads((Path(d) / "s.json").read_text(encoding="utf-8"))["matched"]["budgets"]["5"]["no_eye"]
        self.assertEqual(node["status"], "scored")
        self.assertEqual(node["query_key_sha256"], twin["query_key_sha256"])
        self.assertAlmostEqual(node["mae_no_eye_by_budget"]["5"], twin["mae"]["M18"], places=12)
        self.assertNotIn("participant_id", path.read_text(encoding="utf-8") if path.exists() else "")
        for lv in ("80", "90"):
            self.assertTrue(0 <= node["intervals"][lv]["personal"]["coverage"] <= 1)

    def test_stage_runs_with_runner_config_only(self):
        # The H100 runner passes runner.protocol() alone; the session protocol must be merged inside (as session_study does).
        with tempfile.TemporaryDirectory() as d, threadpool_limits(limits=1):
            path = Path(d) / "r.json"
            runner.write_track(runner.RELIABILITY_STAGES[0], self.frame, runner.protocol(), path)
            node = json.loads(path.read_text(encoding="utf-8"))["reliability"]
            runner.write_track(runner.RELIABILITY_STAGES[0], self.frame, CFG, Path(d) / "merged.json")
            merged = json.loads((Path(d) / "merged.json").read_text(encoding="utf-8"))["reliability"]
        self.assertEqual(node, merged)

    def test_theme_design_runs_with_guards(self):
        with threadpool_limits(limits=1):
            node = ri.evaluate(self.frame, CFG, "held_theme")
        self.assertIn(node["status"], ("scored", "insufficient_ids"))


class Scorer(unittest.TestCase):
    def node(self, **over):
        pos = {"gain": .5, "percent": 5., "id_ci95": [.1, .9]}
        neg = {"gain": -.01, "percent": -.1, "id_ci95": [-.05, .03]}
        lv = lambda cov: {"personal": {"coverage": cov}, "global-personal": dict(pos), "shuffled-personal": dict(pos),
                          "raw-personal": dict(neg)}
        n = {"status": "scored", "ids": 100, "intervals": {"80": lv(.84), "90": lv(.94)},
             "selective": {"random-personal_aurc": dict(pos), "raw-personal_aurc": dict(neg)},
             "acquisition": {"personal@0.5": {"value": -.001, "id_ci95": [-.004, .002]}}}
        for k, v in over.items():
            n[k] = v
        return n

    def test_labels(self):
        r = score_reliability.rules(self.node())
        self.assertTrue(r["label_replicates_local_reliability"])
        self.assertTrue(r["label_hard_is_not_fixable"])
        self.assertEqual(r["label_ranking"], "support_magnitude_suffices")
        bad = self.node()
        bad["intervals"]["90"]["personal"]["coverage"] = .80
        self.assertFalse(score_reliability.rules(bad)["R1_validity"])
        sign = self.node()
        sign["selective"]["random-personal_aurc"] = {"gain": -.1, "id_ci95": [.01, .2]}  # point sign also required
        self.assertFalse(score_reliability.rules(sign)["S1_selective"])
        missing = self.node(acquisition={})
        self.assertFalse(score_reliability.rules(missing)["complete"])

    def test_invalid_without_provenance_or_twin(self):
        new = {"reliability/pre_video/held_id/available": {"reliability": self.node()}}
        out = score_reliability.score_receipts(new, {})
        self.assertFalse(out["run_valid"])
        self.assertIn("code_provenance_unchecked", out["validity_problems"])
        self.assertIn("internal_m18_parity_mae", out["validity_problems"])

    def test_v5_requires_zero_conformal_cap_hits(self):
        # Frozen V5: 0 cap hits. Only the integer 0 passes; missing, malformed, negative and positive counts fail.
        for caps, ok in [(0, True), (None, False), ("0", False), (0.0, False), (False, False), (-1, False),
                         (1, False), (3, False)]:
            node = self.node()
            if caps is not None:
                node["conformal_cap_hits"] = caps
            out = score_reliability.score_receipts({"reliability/pre_video/held_id/available": {"reliability": node}}, {})
            self.assertEqual("primary_conformal_cap_hits" not in out["validity_problems"], ok, caps)


if __name__ == "__main__":
    unittest.main()
