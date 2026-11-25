"""Cloud package: scorer refusals and frozen rules (hand-built receipts), privacy and mode guards, and one complete
fixture-mode run of the eye-free study on a synthetic raw release (raw BDF -> features -> E3/E4/E5 -> scorer)."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from physiotrust import cloud, score_cloud as SC
from physiotrust import synthetic_raw as S

H = SC.HISTORICAL
PROV = SC.expected_provenance()


def _iv(cov, isc):
    return {"coverage": cov, "interval_score": isc}


def _node(gain=0.5, ci=(0.1, 0.9), cov=0.9, ids=40):
    lv = {arm: _iv(cov, 7.0) for arm in ("personal", "global")}
    return {"ids": ids, "conformal_cap_hits": 0, "intervals": {"80": dict(lv), "90": dict(lv, **{"global-personal": {"gain": gain, "id_ci95": list(ci)}})}}


def _b(**kw):
    return {"node": _node(**kw)}


def receipt(**over):
    par = {"ids": H["ids"], "queries": H["queries"], "query_key_sha256": H["query_key_sha256"],
           "mae_no_eye_by_budget": dict(H["mae_no_eye_by_budget"]), "intervals": copy.deepcopy(H["intervals"])}
    r = {"mode": "organizer_mount", "job_status": "completed", **PROV,
         "extraction": {"eye_access_violations": 0, "recordings_without_violation_report": 0},
         "stages": {"E3_E4": {"status": "computed"}, "E5": {"status": "computed"}},
         "E3_E4": {"parity": par,
                   "one_slot_contrast": {"margin": 0.01, "accuracy": {"id_ci90": [-0.004, 0.003]},
                                         "reliability": {"global_minus_personal_isc90": 0.3, "id_ci95": [0.1, 0.5]}},
                   "budgets": {k: {"node": _node(), "rules": {}} for k in SC.BUDGETS},
                   "usable_support": {k: {"sessions_with_zero": 0} for k in SC.BUDGETS}},
         "E5": {"2": {"status": "scored", "held_ids": 40, "budgets": {"0": _b(ids=40), "5": _b(ids=40)}},
                "5": {"status": "insufficient_held_ids", "held_ids": 4}}}
    for path, value in over.items():
        node = r
        keys = path.split("__")
        for k in keys[:-1]:
            node = node[k]
        if value is KeyError:
            del node[keys[-1]]
        else:
            node[keys[-1]] = value
    return r


class Scorer(unittest.TestCase):
    def test_valid_receipt_scores_identical_parity(self):
        d = SC.score(receipt())
        self.assertEqual(d["status"], "scored")
        self.assertEqual(d["E3"]["parity"], "identical")
        self.assertEqual(d["E4"]["label"], "reliability_before_accuracy")
        self.assertEqual(d["E5"]["scored_cohorts"], ["2"])  # the small cohort is reported, never pooled
        self.assertEqual(d["E5"]["cohorts"]["5"]["status"], "insufficient_held_ids")

    def test_eye_violations_must_be_integer_zero(self):
        for bad in (None, "0", 0.0, False, -1, 1, 3):
            d = SC.score(receipt(extraction__eye_access_violations=bad))
            self.assertEqual(d["status"], "refused", bad)
            self.assertIn("eye_access_violations_not_zero", d["problems"])
        self.assertEqual(SC.score(receipt(extraction__eye_access_violations=KeyError))["status"], "refused")

    def test_missing_malformed_nonfinite_negative(self):
        cases = [dict(E3_E4__parity__ids=-1), dict(E3_E4__parity__queries="4195"), dict(E3_E4__parity__ids=KeyError),
                 dict(E3_E4__one_slot_contrast__accuracy__id_ci90=[0.1]),
                 dict(E3_E4__one_slot_contrast__accuracy__id_ci90=[0.2, 0.1]),
                 dict(E3_E4__one_slot_contrast__reliability__global_minus_personal_isc90=None),
                 dict(E3_E4__budgets__1__node__intervals__90__personal__coverage=1.5),
                 dict(E3_E4__budgets__3__node__conformal_cap_hits=-2), dict(E3_E4__usable_support__10=KeyError),
                 dict(job_status="partial_stages"), dict(stages__E5__status="time_budget_exceeded"), dict(E5={}),
                 dict(mode="synthetic_fixture"), dict(E3_E4__one_slot_contrast__margin=0.5),
                 dict(code_sha256="0" * 64), dict(protocol_sha256=KeyError), dict(E5__5={"status": "crashed"}),
                 dict(E5__2__budgets__5=_b(ids=5)), dict(E3_E4__one_slot_contrast__reliability__global_minus_personal_isc90=None)]
        for over in cases:
            self.assertEqual(SC.score(receipt(**over))["status"], "refused", over)
        self.assertEqual(SC.score([])["status"], "refused")

    def test_nan_and_infinity_text_refused_at_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            for token in ("NaN", "Infinity", "-Infinity"):
                path = Path(tmp) / "r.json"
                path.write_text(json.dumps(receipt()).replace('"queries": 4195', f'"queries": {token}'), encoding="utf-8")
                self.assertEqual(SC.main([str(path)]), 1)

    def test_population_and_number_differences(self):
        d = SC.score(receipt(E3_E4__parity__queries=4100))
        self.assertEqual(d["E3"]["parity"], "population_differs_not_assessable")
        mae = dict(H["mae_no_eye_by_budget"], **{"5": H["mae_no_eye_by_budget"]["5"] + 5e-7})
        d = SC.score(receipt(E3_E4__parity__mae_no_eye_by_budget=mae))
        self.assertEqual(d["E3"]["parity"], "equivalent_within_reader_rounding")
        mae = dict(H["mae_no_eye_by_budget"], **{"5": H["mae_no_eye_by_budget"]["5"] + 1e-4})
        d = SC.score(receipt(E3_E4__parity__mae_no_eye_by_budget=mae))
        self.assertEqual(d["E3"]["parity"], "population_identical_numbers_differ")

    def test_e4_labels(self):
        acc = "E3_E4__one_slot_contrast__accuracy__id_ci90"
        rel = "E3_E4__one_slot_contrast__reliability__id_ci95"
        self.assertEqual(SC.score(receipt(**{acc: [-0.03, -0.02]}))["E4"]["label"], "both_improve")
        self.assertEqual(SC.score(receipt(**{rel: [-0.1, 0.5]}))["E4"]["label"], "no_reliability_gain")
        self.assertEqual(SC.score(receipt(**{acc: [-0.005, 0.02]}))["E4"]["label"], "inconclusive")
        self.assertEqual(SC.score(receipt(**{acc: [0.012, 0.03]}))["E4"]["label"], "reliability_gain_accuracy_worse")
        self.assertFalse(SC.score(receipt(**{acc: [-0.005, 0.02]}))["E4"]["H4_supported"])

    def test_e5_rules(self):
        d = SC.score(receipt(E5__2__budgets__5=_b(cov=0.70)))
        self.assertFalse(d["E5"]["calibration_transfers"])
        d = SC.score(receipt(E5__2__budgets__5=_b(gain=0.2, ci=(-0.1, 0.4))))
        self.assertFalse(d["E5"]["personalization_transfers"])
        d = SC.score(receipt(E5={"5": {"status": "insufficient_held_ids"}}))
        self.assertEqual(d["E5"]["calibration_transfers"], "not_assessable")
        self.assertEqual(SC.score(receipt(E5__2__held_ids=-3))["status"], "refused")


class Guards(unittest.TestCase):
    def test_output_with_code_pattern_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                cloud._write(Path(tmp) / "x.json", {"note": "P9001"})
            cloud._write(Path(tmp) / "y.json", {"note": "aggregate"})

    def test_code_fingerprint_is_platform_independent(self):
        # The E3-E5 receipt exposed this: Path ordering is case-insensitive on Windows, so the aggregate must be built
        # from the sorted POSIX strings, which gives the same value on every platform.
        import hashlib
        m = cloud.code_manifest()
        files = m["files"]
        self.assertIn("FREEZE_E3_E5.md", files)

        def agg(keys):
            return hashlib.sha256("".join(f"{k}\t{files[k]}\n" for k in keys).encode()).hexdigest()

        self.assertEqual(m["sha256"], agg(sorted(files)))
        self.assertNotEqual(sorted(files), sorted(files, key=str.lower))  # the two orders really differ here
        self.assertNotEqual(m["sha256"], agg(sorted(files, key=str.lower)))

    def test_mounted_mode_reads_only_the_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cloud.run(tmp, Path(tmp).parent / "pt-out-never", mounted=True)


class FixtureRun(unittest.TestCase):
    """Complete eye-free study on 24 synthetic people in 3 cohorts (about 2-4 minutes on a laptop CPU)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pt-cloud-")
        root = Path(cls.tmp.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S.write_release(root / "release", n_people=24, cohorts=("2", "3", "4"))
        cls.receipt = cloud.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completed_without_eye_access(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r["extraction"]["counts"].get("successful_recordings"), 24)
        self.assertEqual(r["population"]["recorded_ids"], 24)

    def test_outputs_are_aggregate_and_hashed(self):
        for name in (cloud.REPORT, cloud.COVERAGE):
            self.assertIsNone(cloud.CODE_PATTERN.search((self.out / name).read_text(encoding="utf-8")))
        self.assertEqual(len((self.out / "SHA256SUMS.txt").read_text().splitlines()), 2)

    def test_scorer_runs_on_fixture_receipt(self):
        d = SC.score(SC.load(self.out / cloud.REPORT), allow_fixture=True)
        self.assertEqual(d["status"], "scored", d.get("problems"))
        self.assertEqual(d["E3"]["parity"], "population_differs_not_assessable")
        self.assertEqual(SC.score(SC.load(self.out / cloud.REPORT))["status"], "refused")  # fixtures never score as real


if __name__ == "__main__":
    unittest.main()
