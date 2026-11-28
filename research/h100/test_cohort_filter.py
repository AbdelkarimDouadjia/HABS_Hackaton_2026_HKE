"""Regressions for metadata-only reserve protection and mounted routing."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import process as official

from . import cohort_filter, runner
from .extract import inventory, release_rows

HERE = Path(__file__).resolve().parent


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


class CohortExclusionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.out = self.root / "out"
        part = [("P1001","1"),("P1002","2"),("P1003","2"),("P1004","4"),("P1005","5"),("P1006","2")]
        trial = [("P1001","1","BAD_RATING"),("P1002","2","5"),("P1003","3","5"),("P1004","","5"),
                 ("P1005","5","TESTSUBJECT"),("P1006","2","6")]
        write_csv(self.data / "participants_train.csv", ("participant_id","cohort","age","gender"),
                  [(pid,c,20,"") for pid,c in part])
        write_csv(self.data / "labels_train.csv",
                  ("participant_id","cohort","day","video","start_marker","end_marker","video_theme",
                   "rating_arousal","rating_valence","final_emotion_label"),
                  [(pid,c,2,"clip.mp4",1,2,"theme",a,"5","neutral") for pid,c,a in trial])
        write_csv(self.data / "markers.csv", ("Start Marker","End Marker","Emotion or task"), [(1,2,"neutral")])
        for pid,c in part:
            p=self.data/"PREPROCESSED"/pid
            p.mkdir(parents=True)
            bdf=p/f"{pid}_day-2_task-emotion-video_multimodal.bdf"
            bdf.write_bytes(b"synthetic path, extraction forbidden in tests")
            bdf.with_suffix(".record_map").write_text('{"stream_map":{}}',encoding="utf-8")
            (p/f"{pid}_day-2_metadata.json").write_text(json.dumps(
                {"dataset_export":{"participant_id":pid,"day":"day2","segments":{"emotion-video":{}},
                  "protocol":"PerfumFemme2025" if pid=="P1006" else "synthetic"},"events":[]}),encoding="utf-8")
        self.policy, self.part, self.trials = cohort_filter.read_assignments(self.data,pin=False)

    def test_committed_proof_covers_the_36_archived_reserve_codes(self):
        result=json.loads((HERE/"cohort_exclusion_proof.json").read_text(encoding="utf-8"))
        cohort_filter.verify_exclusion_proof(result)
        self.assertEqual(result["protected_codes_covered_by_c1_exclusion"],36)

    def test_bad_proof_prevents_any_dataset_access(self):
        with patch.object(cohort_filter, "verify_exclusion_proof", side_effect=ValueError("invalid proof")):
            with patch.object(cohort_filter,"read_assignments") as reader:
                with self.assertRaisesRegex(ValueError,"invalid proof"):
                    cohort_filter.mounted_exclusions(self.data)
                reader.assert_not_called()

    def test_drift_in_either_official_metadata_table_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"differs from the audited release"):
            cohort_filter.mounted_exclusions(self.data)

    def test_c1_labels_are_filtered_before_target_conversion(self):
        rows, counts = release_rows(self.data, self.policy.excluded)
        self.assertFalse(any(r["cohort"]=="1" for r in rows))
        self.assertEqual(counts.get("invalid_labels_or_day_marker",0),0)

    def test_disagreement_and_missing_cohort_denies_the_entire_code(self):
        self.assertEqual(self.policy.ambiguous,{"P1003","P1004"})
        self.assertFalse({"P1003","P1004"}&self.policy.cohorts.keys())

    def test_masked_code_is_excluded_even_with_known_cohort(self):
        self.assertEqual(self.policy.masked,{"P1005"})
        self.assertNotIn("P1005",self.policy.cohorts)

    def test_conflicting_sidecar_denies_all_sessions_for_that_code(self):
        blocked, audit=cohort_filter.session_exclusions(self.data,self.policy)
        self.assertEqual(blocked,{"P1006"})
        self.assertEqual(audit["additional_codes_excluded_for_conflicting_session_metadata"],1)
        records,_,_=inventory(self.data,self.policy.excluded|blocked)
        self.assertEqual([r.trials[0]["participant_id"] for r in records],["P1002"])

    def test_exact_registered_entrypoint_calls_the_mounted_route(self):
        def substitute(value):
            return self.data if str(value)=="/data" else Path(value)
        # The organizer mount is routed to the current frozen campaign, E10 (physiotrust/FREEZE_E10.md).
        with patch.object(official,"Path",side_effect=substitute), patch("physiotrust.campaign_e10.process") as route:
            official.process(self.data,self.out)
            route.assert_called_once_with(self.data,self.out)

    def test_mounted_runner_never_enqueues_c1_or_reads_private_roles(self):
        blocked, info=cohort_filter.session_exclusions(self.data,self.policy)
        observed=[]
        def extraction(tasks,cfg,workers,stop,measure,progress):
            observed.extend(t.trials[0]["participant_id"] for t in tasks)
            return [],Counter(attempted_recordings=len(tasks),zero_aligned_recordings=len(tasks)),[],None
        base=runner.capacity
        with (patch.object(cohort_filter,"mounted_exclusions",return_value=(
                      self.policy.excluded|blocked, self.policy.evidence|info)),
              patch.object(runner,"capacity",side_effect=lambda root,out,mount:base(root,out,False)),
              patch.object(runner.full_data,"load_roles") as load_roles,
              patch.object(runner.full_data,"run_extraction",side_effect=extraction),
              patch.object(runner.subprocess,"run",return_value=type("R",(),{"stdout":"{}"})())):
            with self.assertRaisesRegex(RuntimeError,"no_aligned_windows"):
                runner.process(self.data,self.out)
            load_roles.assert_not_called()
        self.assertEqual(observed,["P1002"])
        files={x.name for x in self.out.iterdir()}
        self.assertEqual(files,{runner.REPORT,"H100_DATASET_COVERAGE.json","H100_GPU_DIAGNOSTICS.json"})
        report=json.loads((self.out/runner.REPORT).read_text(encoding="utf-8"))
        self.assertEqual(report["measured_coverage"]["selected_recordings"],1)
        self.assertNotIn("P1001",(self.out/runner.REPORT).read_text(encoding="utf-8"))

    def test_full_local_route_still_requires_private_role_validation(self):
        with self.assertRaisesRegex(ValueError,"full local protocol requires"):
            runner.run(self.data,self.out,full_local=True)

    def test_partial_extraction_retains_session_denominators(self):
        d=runner.extraction_coverage(dict(attempted_recordings=2,successful_recordings=1,
                 timed_out_recordings=1,unattempted_recordings=1),selected=3,available=3,all_labeled=6)
        self.assertEqual((d["successful_recordings"],d["available_labeled_sessions"],d["eligible_labeled_sessions"]),(1,3,6))
        self.assertFalse(d["all_selected_recordings_successful"])

    def test_frozen_reserved_result_is_unchanged(self):
        path=HERE.parents[1]/"docs/physiology/VERIFIED_AGGREGATE_RECEIPT.json"
        payload=path.read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(sha256(payload).hexdigest(),"b885b437a66aca9ae9eee1371637aeae24edda6339ca2d6473c338de56c82977")
