"""PROJECT OMEGA — FINAL OFFENSIVE P0 Verification Suite.

Tests:
  - Shared fail-closed receipt contract (`receipt_contract.py`) & external trusted provenance boundary
  - Type coercion bans (bool as int), nested duplicate keys, NaN/Inf/1e309 overflow, tagged unbounded round-trip
  - E19 Fréchet intersection invariant & deterministic C=[1,1,0,0], F=[0,0,1,1] -> U=0.0 across bag patterns
  - Valid +inf propagation from joint_max_score through tagged Stage D thresholds & scorer
  - All 9 E20 adversarial decision taxonomy cases & scorer refusals
  - Team 24 crop-first resampling leak check & end-to-end E20 BDF pre-rating causality check
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e20 as C20
from physiotrust import e20_temporal as E20T
from physiotrust import receipt_contract as RC
from physiotrust import score_e19 as S19
from physiotrust import score_e20 as S20
from physiotrust.interfaces import evidence_planner as EP
from physiotrust.raw import cohort_filter as C
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


def _mounted_fake_ce() -> dict:
    return {
        "policy": C.POLICY_ID,
        "source_metadata_sha256": dict(C.PINNED_TABLES),
        "frozen_protection_proof_passed": True,
        "c1_recorded_codes_excluded": 113,
        "protected_codes_proved_excluded_in_local_audit": 36,
        "eligible_cohorts_after_metadata_filter": ["2", "3"],
    }


class TestSharedReceiptContractAndProvenance(unittest.TestCase):
    def test_strict_json_rejects_nested_dup_constants_overflow_and_bool_coercion(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name, raw in (
                ("nested_dup.json", '{"a": {"x": 1, "x": 2}}'),
                ("nan.json", '{"x": NaN}'),
                ("pos_inf.json", '{"x": Infinity}'),
                ("neg_inf.json", '{"x": -Infinity}'),
                ("overflow_309.json", '{"x": 1e309}'),
                ("overflow_9999.json", '{"x": 1e9999}'),
            ):
                fp = p / name
                fp.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError, msg=name):
                    RC.strict_load_json(fp)

        # Boolean coercion strictly forbidden
        self.assertIsNone(RC.exact_int(True, lo=0))
        self.assertIsNone(RC.exact_int(False, lo=0))
        self.assertEqual(RC.exact_int(1, lo=0), 1)
        self.assertIsNone(RC.exact_finite_float(True))
        self.assertIsNone(RC.exact_bool(1))

    def test_tagged_unbounded_roundtrip_distinguishes_inf_from_none(self):
        vals = [math.inf, -math.inf, None, 0.0, 2.5]
        encoded = [RC.encode_unbounded(v) for v in vals]
        self.assertEqual(encoded[0], {RC.UNBOUNDED_TAG_KEY: "+inf"})
        self.assertEqual(encoded[1], {RC.UNBOUNDED_TAG_KEY: "-inf"})
        self.assertIsNone(encoded[2])
        raw = json.dumps(encoded, allow_nan=False)
        decoded = [RC.decode_unbounded(item) for item in json.loads(raw)]
        self.assertEqual(decoded[0], math.inf)
        self.assertEqual(decoded[1], -math.inf)
        self.assertIsNone(decoded[2])
        self.assertEqual(decoded[3], 0.0)
        self.assertEqual(decoded[4], 2.5)
        with self.assertRaises(ValueError):
            RC.decode_unbounded(True)
        with self.assertRaises(ValueError):
            RC.decode_unbounded({RC.UNBOUNDED_TAG_KEY: "bad"})

    def test_forged_mounted_receipt_cannot_promote_planner_without_trusted_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            write_release(base / "rel", n_people=12, seed=71)
            r20 = C20.run(base / "rel", base / "out20", mounted=False, workers=2, n_surrogates=9)
            self.assertEqual(r20["contract_version"], RC.CONTRACT_VERSION)

            # Construct an internally consistent organizer_mount receipt (relabelled/forged local receipt)
            forged = copy.deepcopy(r20)
            forged["mode"] = "organizer_mount"
            forged["cohort_exclusion"] = _mounted_fake_ce()
            forged["stage0"]["eligible_participants"] = 211
            forged["stage0"]["eligible_videos"] = 252
            forged["E20"]["analysis"]["stage0"] = forged["stage0"]
            forged["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_participants"] = 211
            forged["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_videos"] = 252
            forged["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_participants_valid_t3"] = 211
            forged["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_videos_valid_t3"] = 252
            forged["E20"]["decisions"] = C20.decide(forged["E20"]["analysis"])

            forged_path = base / "forged_e20.json"
            forged_path.write_text(json.dumps(forged, allow_nan=False), encoding="utf-8")

            # Without external trusted provenance, ledger MUST remain Blocked (never Empirically validated!)
            ledger_no_prov = EP.campaign_status_ledger(e20_receipt=forged_path)
            self.assertEqual(ledger_no_prov["E20"]["evidence_class"], "Blocked")
            self.assertFalse(ledger_no_prov["E20"]["trusted_provenance_verified"])

            # Create a matching external trusted provenance envelope and verify bound
            prov_path = base / "prov_e20.json"
            rec_sha = hashlib.sha256(forged_path.read_bytes()).hexdigest()
            prov_doc = {
                "schema_version": RC.PROVENANCE_VERSION,
                "provenance_source": RC.TRUSTED_PROVENANCE_SOURCE,
                "campaign_id": "E20",
                "execution_revision": "31ea99d5c81d0740ba30e1ffd3d87f6912f8ddb3",
                "protocol_lf_sha256": S20.PINNED_PROTOCOL_LF_SHA256,
                "code_sha256": C20.code_manifest()["sha256"],
                "scorer_revision": S20.SCORER_REVISION,
                "authorized_population_scope": RC.AUTHORIZED_POPULATION_SCOPE,
                "organizer_job_id": "habs-job-synthetic-test",
                "organizer_workflow_run_id": "999999",
                "required_stages_completed": True,
                "sha256sums_verified": True,
                "independent_validation_decision": "GO_TECHNICAL",
                "artifact_sha256": {"receipt": rec_sha},
            }
            prov_path.write_text(json.dumps(prov_doc, allow_nan=False), encoding="utf-8")

            # Exact binding passes
            ledger_ok = EP.campaign_status_ledger(e20_receipt=forged_path, e20_provenance=prov_path)
            self.assertEqual(ledger_ok["E20"]["evidence_class"], "Empirically validated")
            self.assertTrue(ledger_ok["E20"]["trusted_provenance_verified"])

            # Boolean coercion inside receipt (extraction & stage0 eye_access_violations=False) MUST fail closed
            bool_tamper = copy.deepcopy(forged)
            bool_tamper["extraction"]["eye_access_violations"] = False
            self.assertIn(
                "eye_access_violations_not_zero",
                S20.score(bool_tamper, provenance_path=prov_path, receipt_path=forged_path)["problems"],
            )
            bool_st0 = copy.deepcopy(forged)
            bool_st0["E20"]["analysis"]["stage0"]["eye_access_violations"] = False
            self.assertIn(
                "stage0_eye_access_violations_nonzero",
                S20.score(bool_st0, provenance_path=prov_path, receipt_path=forged_path)["problems"],
            )

            # Missing decision_category MUST fail closed
            miss_cat = copy.deepcopy(forged)
            miss_cat["E20"]["decisions"].pop("decision_category", None)
            self.assertIn(
                "decision_category:stored_label_mismatch",
                S20.score(miss_cat, provenance_path=prov_path, receipt_path=forged_path)["problems"],
            )

            # Valid-T3 support below 150/200 MUST fail closed even if total participants >= 150 and videos >= 200
            low_t3 = copy.deepcopy(forged)
            low_t3["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_participants_valid_t3"] = 149
            low_t3["E20"]["analysis"]["primary_person_disjoint_5fold"]["n_videos_valid_t3"] = 199
            probs_t3 = S20.score(low_t3, provenance_path=prov_path, receipt_path=forged_path)["problems"]
            self.assertIn("mounted_participants_valid_t3_below_150", probs_t3)
            self.assertIn("mounted_videos_valid_t3_below_200", probs_t3)

            # Mutating 1 byte of the receipt on disk invalidates external provenance digest binding
            forged_path.write_text(json.dumps(forged, indent=2, allow_nan=False), encoding="utf-8")
            ledger_tampered = EP.campaign_status_ledger(e20_receipt=forged_path, e20_provenance=prov_path)
            self.assertEqual(ledger_tampered["E20"]["evidence_class"], "Blocked")


class TestE19UsefulCoverageAndInfinity(unittest.TestCase):
    def test_frechet_intersection_and_bag_patterns(self):
        # Deterministic C=[1,1,0,0], F=[0,0,1,1] -> C=0.5, F=0.5, U=0.0 (never 0.25)
        patterns = [
            ("disjoint_half", np.array([1, 1, 0, 0], float), np.array([0, 0, 1, 1], float), np.ones(4)),
            ("all_covered_finite", np.array([1, 1, 1, 1], float), np.array([1, 1, 1, 1], float), np.ones(4)),
            ("all_uncovered_finite", np.array([0, 0, 0, 0], float), np.array([1, 1, 1, 1], float), np.ones(4)),
            ("all_unbounded_vacuous", np.array([1, 1, 1, 1], float), np.array([0, 0, 0, 0], float), np.ones(4)),
            ("partial_unequal_weights", np.array([1, 0, 1, 1, 0], float), np.array([1, 1, 0, 1, 0], float), np.array([0.4, 0.4, 0.05, 0.05, 0.1])),
        ]
        for label, cov, fin, w in patterns:
            w_n = w / np.sum(w)
            C_val = float(np.sum(w_n * cov))
            F_val = float(np.sum(w_n * fin))
            U_val = float(np.sum(w_n * (cov * fin)))
            lo = max(0.0, C_val + F_val - 1.0)
            hi = min(C_val, F_val)
            self.assertGreaterEqual(U_val, lo - 1e-12, label)
            self.assertLessEqual(U_val, hi + 1e-12, label)
            if label == "disjoint_half":
                self.assertEqual(C_val, 0.5)
                self.assertEqual(F_val, 0.5)
                self.assertEqual(U_val, 0.0)

    def test_valid_infinity_propagation_and_sparse_bags(self):
        sig = np.ones(2)
        c = np.ones(2)
        self.assertEqual(C19.joint_max_score(np.array([[np.inf, 1.0]]), sig, c)[0], math.inf)
        self.assertEqual(C19.joint_max_score(np.array([[1.0, np.inf]]), sig, c)[0], math.inf)
        self.assertAlmostEqual(C19.joint_max_score(np.array([[2.0, np.nan]]), sig, c)[0], 2.0)
        self.assertTrue(math.isnan(C19.joint_max_score(np.array([[np.nan, np.nan]]), sig, c)[0]))
        self.assertAlmostEqual(C19.joint_max_score(np.array([[1.5, 3.0]]), sig, c)[0], 3.0)

        self.assertTrue(C19.hcp_quantile([[float(i)] for i in range(8)], alpha=0.10)["is_infinite"])
        self.assertFalse(C19.hcp_quantile([[float(i)] for i in range(9)], alpha=0.10)["is_infinite"])

        # Exact rational ceil(4*35/5) == 28 (avoids IEEE-754 float (1-0.20)*35 = 28.000000000000004 -> 29)
        t_bags_35, n_id = C19.participant_session_fraction_scores({"P1": [float(k) for k in range(1, 36)]}, epsilon=0.20)
        self.assertEqual(n_id, 1)
        self.assertEqual(t_bags_35[0][0], 28.0)

    def test_stage_c_per_policy_cal_and_unequal_session_frechet_bounds(self):
        from physiotrust.synthetic import cohort as synthetic_cohort
        frame = synthetic_cohort(n_people=20, clips=16, seed=911)
        frame["cohort"] = "2"
        a19 = C19.analyse(frame)
        sc = a19["Stage_C_causal_budget"]
        self.assertEqual(sc["calibration_mode"], "per_policy_cal_split_conformal")
        self.assertIsInstance(sc.get("tau_stop_fit_only_by_fold"), list)
        self.assertGreaterEqual(len(sc["tau_stop_fit_only_by_fold"]), 2)
        for pol in ("FIXED_K5", "FIXED_K10", "ADAPTIVE_CAUSAL"):
            pnode = sc["policies"][pol]
            self.assertEqual(set(pnode.keys()), {"sessions", "mean_nominal_support", "mean_usable_support", "late_cov", "late_joint", "late_wid"})
            fnode = sc["matched_evidence_cost_frontier"][pol]
            self.assertIn("late_isc", fnode)
            self.assertIn("late_mae", fnode)
            self.assertIn("pareto_dominated", fnode)
        se = a19["Stage_E_usable_assurance"]
        self.assertIsNotNone(se["useful_and_covered_rate_participant_balanced"])
        self.assertIsNotNone(se["worst_modality_cov"])
        u_pb = se["useful_and_covered_rate_participant_balanced"]
        f_pb = se["finite_interval_availability_participant_balanced"]
        c_pb = se["formal_joint_coverage_participant_balanced"]
        self.assertGreaterEqual(u_pb, max(0.0, c_pb + f_pb - 1.0) - 1e-12)
        self.assertLessEqual(u_pb, min(c_pb, f_pb) + 1e-12)

        # Unequal session sizes: query-pooled u_rate can exceed session-mean math_joint without failing scorer,
        # while participant-balanced u_pb > math_joint MUST still be refused.
        manifest = C19.code_manifest()
        mock_pols = {
            p: {"sessions": 16, "mean_nominal_support": 5.0, "mean_usable_support": 5.0, "late_cov": 0.9, "late_joint": 0.85, "late_wid": 1.2}
            for p in ("FIXED_K5", "FIXED_K10", "ADAPTIVE_CAUSAL")
        }
        mock_frontier = {
            p: {**v, "late_isc": 2.0, "late_mae": 0.7, "pareto_dominated": False}
            for p, v in mock_pols.items()
        }
        mock_analysis = {
            "sessions": 16,
            "queries": 72,
            "query_key_sha256": "abc",
            "stage_a_query_key_parity": True,
            "fold_commitments": [{"fold": 0, "held_sessions": 16, "held_queries": 72, "query_key_sha256": "abc", "target_mask_sha256": "def"}],
            "Stage_A_parity": {
                "query_key_sha256": "abc",
                "levels": {"90": {"isc_rel_change_sub_vs_cf": [0.1, [0.05, 0.15]], "SPLIT_SUB": {"joint_ci95": [0.4, 0.6]}, "MAX_SCORE": {"joint_ci95": [0.8, 0.95]}}},
                "split": {"split_sub_infinite_coordinates": {"90": 0}, "bonferroni_infinite_coordinates": {"90": 1}},
            },
            "Stage_B_hcp": {"evaluated_targets": list(C19.E.TARGETS), "m_eff_by_fold": [{"fold": 0, "m_eff_by_coordinate": {t: 12 for t in C19.E.TARGETS}}], "min_m_eff_across_all_folds_coords": 12},
            "Stage_C_causal_budget": {
                "common_late_queries_evaluated": 72,
                "horizon_key_sha256": "abc",
                "calibration_mode": "per_policy_cal_split_conformal",
                "adversarial_perturbation_audit": {"future_support_invariant": True, "future_missingness_invariant": True, "future_outcome_invariant": True},
                "policies": mock_pols,
                "matched_evidence_cost_frontier": mock_frontier,
            },
            "Stage_D_session_fraction": {
                "any_finite_eligibility": {
                    "primary_fold_thresholds_tagged": [1.5],
                    "session_fraction_ge80_rate": 0.9,
                    "finite_query_availability": 1.0,
                    "ci95": [0.85, 0.95],
                }
            },
            "Stage_E_usable_assurance": {
                "mathematical_joint_coverage": 0.50,
                "formal_query_joint_coverage": 64 / 72,
                "finite_interval_availability": 1.0,
                "useful_and_covered_rate": 64 / 72,
                "useful_and_covered_numerator": 64,
                "useful_and_covered_denominator": 72,
                "finite_queries_numerator": 72,
                "formal_joint_covered_queries_numerator": 64,
                "useful_and_covered_rate_participant_balanced": 0.50,
                "finite_interval_availability_participant_balanced": 1.0,
                "formal_joint_coverage_participant_balanced": 0.50,
                "worst_modality_cov": 0.85,
                "width_ratio_vs_stage_a_cf": 1.5,
            },
        }
        rec_unequal = {
            "contract_version": RC.CONTRACT_VERSION,
            "mode": "synthetic_fixture",
            "protocol_lf_sha256": S19.PINNED_PROTOCOL_LF_SHA256,
            "code_sha256": manifest["sha256"],
            "job_status": "completed",
            "extraction": {
                "eye_access_violations": 0,
                "recordings_planned": 16,
                "unresolved_recording_manifest_sha256": C19.EMPTY_SHA256,
                "recordings_without_violation_report": 0,
                "counts": {"attempted_recordings": 16, "unattempted_recordings": 0, "timed_out_recordings": 0},
            },
            "stages": {"E19_assurance": {"status": "computed"}},
            "E19": {"status": "computed", "analysis": mock_analysis, "decisions": C19.decide(mock_analysis)},
        }
        self.assertEqual(S19.score(rec_unequal, allow_fixture=True)["status"], "scored")

        bad_pb = copy.deepcopy(rec_unequal)
        bad_pb["E19"]["analysis"]["Stage_E_usable_assurance"]["useful_and_covered_rate_participant_balanced"] = 0.75
        self.assertIn("impossible_intersection:participant_balanced_frechet_violated", S19.score(bad_pb, allow_fixture=True)["problems"])

        # Worker A regression probes: bool coercion True==1 in Stage C queries, stripped policies/frontier MUST refuse
        bool_c = copy.deepcopy(rec_unequal)
        bool_c["E19"]["analysis"]["queries"] = 1
        bool_c["E19"]["analysis"]["fold_commitments"][0]["held_queries"] = 1
        bool_c["E19"]["analysis"]["Stage_C_causal_budget"]["common_late_queries_evaluated"] = True
        self.assertIn("Stage_C_late_query_horizon_mismatch", S19.score(bool_c, allow_fixture=True)["problems"])

        stripped_c = copy.deepcopy(rec_unequal)
        stripped_c["E19"]["analysis"]["Stage_C_causal_budget"]["policies"] = {}
        self.assertIn("Stage_C_policies_or_frontier_invalid", S19.score(stripped_c, allow_fixture=True)["problems"])


class TestE20DecisionsAndInformationTime(unittest.TestCase):
    def _make_analysis(
        self,
        *,
        stage0_ok: bool = True,
        n_pairs: int = 100,
        t3_t2: tuple | None = (0.04, [0.02, 0.06]),
        surr_t2: tuple | None = (0.0, [-0.02, 0.02]),
        diff: tuple | None = (0.04, [0.01, 0.07]),
    ) -> dict:
        contrasts: dict = {}
        if t3_t2 is not None:
            contrasts["T3_minus_T2"] = {"mean": t3_t2[0], "se": 0.01, "ci95": t3_t2[1]}
        if surr_t2 is not None:
            contrasts["T3_SURR_minus_T2"] = {"mean": surr_t2[0], "se": 0.01, "ci95": surr_t2[1]}
        if diff is not None:
            contrasts["paired_real_minus_surr_differential"] = {"mean": diff[0], "se": 0.015, "ci95": diff[1]}
        return {
            "stage0": {"stage0_passed": stage0_ok, "eye_access_violations": 0},
            "repeated_exposure_policy": "first_exposure_only",
            "repeated_exposure_audit": {"silent_averaging_performed": False},
            "primary_person_disjoint_5fold": {
                "n_participants": 160,
                "n_videos": 210,
                "untied_fold_matched_pairs": n_pairs,
                "arm_mean_concordance": {"T0": 0.51, "T1": 0.53, "T2": 0.55, "T3": 0.59, "T3_SURR": 0.55},
                "contrasts": contrasts,
            },
        }

    def test_all_nine_adversarial_e20_decision_cases(self):
        # 1. Positive real & positive surrogate -> control failure
        d1 = C20.decide(self._make_analysis(t3_t2=(0.06, [0.04, 0.08]), surr_t2=(0.03, [0.01, 0.05]), diff=(0.03, [0.01, 0.05])))
        self.assertEqual(d1["primary_e20_status"], "surrogate_control_failed_positive")

        # 2. Positive real but non-positive paired differential -> gain not established
        d2 = C20.decide(self._make_analysis(t3_t2=(0.03, [0.01, 0.05]), surr_t2=(0.01, [-0.01, 0.03]), diff=(0.02, [-0.005, 0.045])))
        self.assertEqual(d2["primary_e20_status"], "t3_not_above_markov1_surrogate")

        # 3. Negative real gain -> excluded
        d3 = C20.decide(self._make_analysis(t3_t2=(-0.02, [-0.04, 0.0]), surr_t2=(0.0, [-0.01, 0.01]), diff=(-0.02, [-0.04, 0.0])))
        self.assertEqual(d3["primary_e20_status"], "practical_gain_excluded")

        # 4. Zero gain with tight CI -> excluded
        d4 = C20.decide(self._make_analysis(t3_t2=(0.0, [-0.005, 0.005]), surr_t2=(0.0, [-0.005, 0.005]), diff=(0.0, [-0.007, 0.007])))
        self.assertEqual(d4["primary_e20_status"], "practical_gain_excluded")

        # 5. Wide CI spanning practical margin -> inconclusive_precision
        d5 = C20.decide(self._make_analysis(t3_t2=(0.005, [-0.01, 0.02]), surr_t2=(0.0, [-0.01, 0.01]), diff=(0.005, [-0.01, 0.02])))
        self.assertEqual(d5["primary_e20_status"], "inconclusive_precision")

        # 6. Positive point < 0.01 and upper CI < 0.01 -> practical_gain_excluded
        d6 = C20.decide(self._make_analysis(t3_t2=(0.004, [0.0005, 0.008]), surr_t2=(0.0, [-0.002, 0.002]), diff=(0.004, [0.001, 0.007])))
        self.assertEqual(d6["primary_e20_status"], "practical_gain_excluded")

        # 7. Missing surrogate control -> surrogate_control_missing
        d7 = C20.decide(self._make_analysis(surr_t2=None))
        self.assertEqual(d7["primary_e20_status"], "surrogate_control_missing")

        # 8. Invalid mounted population (<150 PIDs) -> score_e20 refuses
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            write_release(base / "rel", n_people=10, seed=55)
            rec = C20.run(base / "rel", base / "out", mounted=False, workers=2, n_surrogates=9)
            bad_pop = copy.deepcopy(rec)
            bad_pop["mode"] = "organizer_mount"
            bad_pop["cohort_exclusion"] = _mounted_fake_ce()
            sc_pop = S20.score(bad_pop)
            self.assertEqual(sc_pop["status"], "refused")
            self.assertIn("mounted_participants_below_150", sc_pop["problems"])

        # 9. Insufficient paired support -> insufficient_data
        d9 = C20.decide(self._make_analysis(n_pairs=0))
        self.assertEqual(d9["primary_e20_status"], "insufficient_data")

    def test_team24_resampling_and_e20_bdf_prerate_causality(self):
        r24 = E20T.audit_team24_crop_first_resampling()
        self.assertGreater(r24["full_segment_resample_changed_samples"], 0)
        self.assertGreater(r24["full_segment_resample_max_abs_diff"], 0.01)
        self.assertEqual(r24["crop_first_resample_changed_samples"], 0)
        self.assertEqual(r24["crop_first_resample_max_abs_diff"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            rel_dir = Path(td) / "rel_causality"
            write_release(rel_dir, n_people=2, seed=2026)
            rc = E20T.audit_e20_prerate_causality(rel_dir, C20.cloud.config())
            self.assertEqual(rc["max_abs_static_feature_diff"], 0.0)
            self.assertEqual(rc["max_abs_gfp_peak_diff"], 0.0)

    def test_valid_t3_support_counts_strictly_exclude_low_triple_trials(self):
        rng = np.random.default_rng(77)
        trials = []
        for p in range(10):
            for v in range(6):
                # Give half the participants short segments (< 8 jumps -> ms_jump_cmi_valid == False)
                n_peaks = 60 if p < 5 else 3
                seg = rng.normal(size=(n_peaks, 8)).astype(np.float32)
                trials.append({
                    "participant_id": f"P{p:03d}",
                    "video": f"vid_{v}",
                    "theme": f"th_{v % 2}",
                    "day": 1,
                    "exposure": 1,
                    "order": v + 1,
                    "duration": 10.0,
                    "rating_arousal": 4.0 + 0.3 * v + 0.1 * p,
                    "gfp_segments": [seg],
                })
        res = E20T.evaluate_e20_ladder(trials, n_folds=5, n_surrogates=9, seed=77)
        pr = res["primary_person_disjoint_5fold"]
        self.assertEqual(pr["n_participants"], 10)
        self.assertLessEqual(pr["n_participants_valid_t3"], 5)
        self.assertLess(pr["valid_t3_observations"], pr["unique_scored_observations"])


if __name__ == "__main__":
    unittest.main()
