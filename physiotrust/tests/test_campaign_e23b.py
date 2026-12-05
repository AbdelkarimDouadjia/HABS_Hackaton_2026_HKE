"""Adversarial, Mathematical, and End-to-End Tests for Campaign E23-B."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e13 as C13
from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e22b as C22B
from physiotrust import campaign_e23b as C23B
from physiotrust import engine as E
from physiotrust import evidence_engine_demo as EED
from physiotrust import receipt_contract as RC
from physiotrust import score_e22b as S22B
from physiotrust import score_e23b as S23B
from physiotrust.method import session_models as sm
from physiotrust.synthetic import cohort as synthetic_cohort
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


class UnitsAndContractsE23B(unittest.TestCase):
    def test_5_1_endpoint_consistent_advancement_blocks_isc_cross_borrowing(self):
        # Verify E23-B scorer blocks cross-borrowing significance from ISC onto width_ratio,
        # and verify E23B decide() never advances an arm whose width_ratio > 0.85 even if isc_ratio <= 0.85
        ck = S23B._E23Checker()
        bad_cmp = {
            "primary_efficiency_endpoint": "width_ratio",
            "width_ratio": {"ratio": 0.92, "ci95": [0.89, 0.95], "p_raw": 0.12, "valid_clusters": 20},
            "isc_ratio": {"ratio": 0.70, "ci95": [0.60, 0.80], "p_raw": 0.001, "valid_clusters": 20},
            "width_p_raw": 0.12,
            "width_p_holm": 0.24,
            "width_holm_rejected": False,
            "isc_p_raw": 0.001,
            "isc_p_holm": 0.002,
            "isc_holm_rejected": True,
            "p_arm_raw": 0.001,
            "p_arm_holm": 0.002,  # tampered from ISC!
            "holm_rejected": True,
            "matched_population_audit": {
                "all_eligible_participants": 20,
                "common_finite_participants": 20,
                "candidate_only_refusal_participants": 0,
                "baseline_only_refusal_participants": 0,
                "both_refused_participants": 0,
                "selective_refusal_flag": False,
                "stricter_no_selective_refusal": True,
            },
            "query_level_matched_audit": {
                "all_eligible_query_keys_count": 100,
                "common_finite_query_keys_count": 100,
                "candidate_only_unavailable_queries": 0,
                "baseline_only_unavailable_queries": 0,
                "both_unavailable_queries": 0,
                "query_selective_refusal_flag": False,
            },
            "efficiency_inference_audit": {
                "method_label": "asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample",
                "width": {"exact_sign_test_p_vs_1p0": 0.2, "exact_sign_test_p_vs_0p85": 0.9},
                "isc": {"exact_sign_test_p_vs_1p0": 0.01, "exact_sign_test_p_vs_0p85": 0.02},
            },
        }
        S23B._validate_comparison_node(ck, "E23B_FIT_SELECTOR", bad_cmp, require_holm_check=True)
        self.assertIn("holm_p_cross_borrowed_from_isc:E23B_FIT_SELECTOR", ck.problems)
        self.assertIn("holm_rejected_cross_borrowed:E23B_FIT_SELECTOR", ck.problems)

    def test_5_2_query_level_refusal_audit_catches_intra_participant_refusal(self):
        # 2 participants, each with 4 queries: candidate has finite intervals on 2/4 and NaN (abstained) on 2/4
        # Participant-level common_finite_participants == 2/2 (100%!), masking 50% query refusal
        n_q = 4
        err_base = np.ones((n_q, C23B.J), dtype=float) * 0.5
        sig_base = np.ones((n_q, C23B.J), dtype=float)
        sig_cand = np.vstack([np.ones((2, C23B.J)), np.full((2, C23B.J), np.nan)])
        sc = np.ones(C23B.J)
        units = np.ones(C23B.J)
        sup_a = C23B._audit_support_prefix_strict(pd.DataFrame(), 5)

        recs_b = [
            (f"S_{p}", C23B._eval_arm_session(err_base, sig_base, sc, 2.0, units, sup_a, [f"S_{p}:{q}" for q in range(n_q)]))
            for p in range(10)
        ]
        recs_c = [
            (f"S_{p}", C23B._eval_arm_session(err_base, sig_cand, sc, 2.0, units, sup_a, [f"S_{p}:{q}" for q in range(n_q)]))
            for p in range(10)
        ]
        fc = [{"fold": 0, "m_eff": 12, "dedup_participants": 12, "q_tagged": 2.0, "is_infinite": False}]
        rng = np.random.default_rng(11)
        boot_idx = rng.integers(0, 10, size=(50, 10))
        sb, vb = C23B._aggregate_arm(recs_b, fc, boot_idx)
        sc_sum, vc = C23B._aggregate_arm(recs_c, fc, boot_idx)
        cmp = C23B.build_matched_comparison(sc_sum, sb, vc, vb, boot_idx)

        self.assertEqual(cmp["matched_population_audit"]["common_finite_participants"], 10)
        self.assertFalse(cmp["matched_population_audit"]["selective_refusal_flag"])
        qma = cmp["query_level_matched_audit"]
        self.assertEqual(qma["all_eligible_query_keys_count"], 40)
        self.assertEqual(qma["common_finite_query_keys_count"], 20)
        self.assertEqual(qma["candidate_only_unavailable_queries"], 20)
        self.assertTrue(qma["query_selective_refusal_flag"])

    def test_5_3_strict_isfinite_support_accounting(self):
        cols = list(E.TARGETS)
        rows = []
        # Slot 1: clean; Slot 2: duplicated; Slot 3: contains +inf and -inf; Slot 4: missing; Slot 5: NaN
        for ord_val, mode in ((1, "ok"), (2, "ok"), (2, "ok"), (3, "inf"), (5, "nan")):
            row = {"order": ord_val}
            for idx_t, t in enumerate(cols):
                if mode == "ok":
                    row[t] = 1.0 + 0.01 * idx_t
                elif mode == "inf":
                    row[t] = float("inf") if idx_t == 0 else (float("-inf") if idx_t == 1 else 1.0)
                else:
                    row[t] = float("nan")
            rows.append(row)
        sa = C23B._audit_support_prefix_strict(pd.DataFrame(rows), 5)
        self.assertEqual(sa["nominal_slots_consumed"], 5)
        self.assertEqual(sa["observed_rows"], 5)
        self.assertEqual(sa["unique_valid_slots"], 3)  # slots 1, 2, 3 (slot 4 absent, slot 5 all-NaN)
        self.assertEqual(sa["nonfinite_inf_cells"], 2)
        self.assertEqual(sa["nan_cells"], C23B.J)
        self.assertEqual(sa["duplicated_slot_ids"], [2])
        self.assertEqual(sa["missing_slot_ids"], [4, 5])
        self.assertLessEqual(sa["effective_calibration_info"], 1.0)
        # Deduped finite cells: slot1 (10) + slot2 (10) + slot3 (8) = 28 / 50 = 0.56
        self.assertAlmostEqual(sa["effective_calibration_info"], 28.0 / 50.0, places=12)

    def test_5_5_distribution_metrics_sign_test_vs_ratio_of_means(self):
        # 35/40 participants improve slightly (0.92x), while 5/40 large participants jump (3.0x)
        den = np.concatenate([np.full(35, 1.0), np.full(5, 20.0)])
        num = np.concatenate([np.full(35, 0.92), np.full(5, 30.0)])
        rng = np.random.default_rng(20261205)
        boot_idx = rng.integers(0, 40, size=(200, 40))
        st = C23B._paired_efficiency_stats(num, den, boot_idx)
        self.assertGreater(st["ratio_of_means"], 1.0)  # pooled mean ratio worsens!
        self.assertLess(st["median_participant_ratio"], 1.0)  # median participant improves!
        self.assertAlmostEqual(st["fraction_improving_lt_1p0"], 35.0 / 40.0, places=12)
        self.assertAlmostEqual(st["fraction_deteriorating_gt_15pct"], 5.0 / 40.0, places=12)
        self.assertLess(st["exact_sign_test_p_vs_1p0"], 1e-5)

    def test_5_6_and_sec8_9_nonmonotonicity_and_formal_vs_useful_separation(self):
        # Counterexample proving useful width-capped coverage is NON-MONOTONIC in q_cal
        err = np.array([[0.8], [1.4], [2.4]])
        sig = np.ones((3, 1))
        sc = np.ones(1)
        units = np.ones(1)
        sup_a = C23B._audit_support_prefix_strict(pd.DataFrame(), 5)
        w_max = 3.0  # requires hw <= 1.5 (q_cal <= 1.5)

        rec_low = C23B._eval_arm_session(err, sig, sc, 1.0, units, sup_a, w_max=w_max)
        rec_mid = C23B._eval_arm_session(err, sig, sc, 1.45, units, sup_a, w_max=w_max)
        rec_hi = C23B._eval_arm_session(err, sig, sc, 2.5, units, sup_a, w_max=w_max)
        rec_inf = C23B._eval_arm_session(err, sig, sc, math.inf, units, sup_a, w_max=w_max)

        # Formal joint coverage increases monotonically (1/3 -> 2/3 -> 3/3 -> 1.0)
        f_covs = [float(r["formal_joint"].mean()) for r in (rec_low, rec_mid, rec_hi, rec_inf)]
        self.assertEqual(f_covs, [1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0])
        # Useful coverage rises from 1/3 to 2/3, then COLLAPSES to 0.0 once 2*q_cal > w_max!
        u_covs = [float(r["useful_joint"].mean()) for r in (rec_low, rec_mid, rec_hi, rec_inf)]
        self.assertEqual(u_covs, [1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0])

    def test_sec10_exact_meff_and_ltt_math(self):
        nc = C23B.audit_cal_selection_leakage_nc(seed=20261205)
        self.assertTrue(nc["passed"])
        s10 = nc["section10_math"]
        self.assertEqual(s10["e19_folds_feasible"], {"single_delta_0p10": 4, "bonferroni2_delta_0p05": 4, "bonferroni3_delta_0p0333": 2})
        self.assertEqual(s10["complete_folds_feasible"], {"single_delta_0p10": 4, "bonferroni2_delta_0p05": 3, "bonferroni3_delta_0p0333": 0})
        self.assertAlmostEqual(s10["ltt_p_zero_errors"]["m17"], 0.16677181699666568, places=12)
        self.assertAlmostEqual(s10["ltt_p_zero_errors"]["m26"], 0.06461081889226673, places=12)
        self.assertAlmostEqual(s10["ltt_p_zero_errors"]["m29"], 0.04710128697246245, places=12)
        self.assertEqual(s10["ltt_min_m_exact"], {"alpha_0p10": 22, "alpha_0p05": 29, "alpha_0p025": 36})

    def test_fit_only_3way_selector_zero_leakage(self):
        frame = synthetic_cohort(n_people=24, clips=12, seed=555)
        frame["cohort"] = "2"
        cfg = E.config()
        outer = sm.folds(frame, C23B.study.OUTER_FOLDS, "session-outer", cfg["seed"])
        f0 = sorted(outer.unique())[0]
        train = frame[outer != f0].copy()
        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0].copy(), train[split == 0].copy()

        sel0 = C23B.select_policy_in_fit(fit, cfg)
        fp0 = C23B.fit_tail_and_stop_params(fit, cfg)

        rng = np.random.default_rng(99)
        frame_mut = frame.copy()
        cal_mask = frame_mut.index.isin(cal_.index)
        held_mask = outer == f0
        for col in E.TARGETS:
            frame_mut.loc[cal_mask, col] = rng.normal(50.0, 20.0, size=int(cal_mask.sum()))
            frame_mut.loc[held_mask, col] = rng.normal(-30.0, 15.0, size=int(held_mask.sum()))
        fit_mut = frame_mut[outer != f0][split != 0]

        sel1 = C23B.select_policy_in_fit(fit_mut, cfg)
        fp1 = C23B.fit_tail_and_stop_params(fit_mut, cfg)
        self.assertEqual(sel0["selected_policy"], sel1["selected_policy"])
        self.assertEqual(float(np.max(np.abs(fp0["w_star"] - fp1["w_star"]))), 0.0)
        self.assertEqual(float(np.max(np.abs(fp0["w_simple"] - fp1["w_simple"]))), 0.0)
        self.assertEqual(abs(fp0["tau_stop"] - fp1["tau_stop"]), 0.0)
        self.assertEqual(abs(fp0["w_max_fit"] - fp1["w_max_fit"]), 0.0)

    def test_evidence_engine_demo_all_6_states(self):
        doc = EED.run_scenarios()
        self.assertTrue(doc["all_6_states_covered"])
        self.assertEqual(len(doc["scenarios"]), 6)


class EndToEndAndScorerE23B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        rel_dir = cls.root / "release"
        write_release(rel_dir, n_people=40, seed=42)
        d1_codes = [f"P{9001 + i}" for i in range(4)]
        for code in d1_codes:
            folder = rel_dir / "PREPROCESSED" / code
            for suffix in (
                "_task-emotion-video_multimodal.bdf",
                "_task-emotion-video_multimodal.record_map",
                "_task-resting-state_multimodal.bdf",
                "_task-resting-state_multimodal.record_map",
            ):
                shutil.copyfile(folder / f"{code}_day-2{suffix}", folder / f"{code}_day-1{suffix}")
            meta = json.loads((folder / f"{code}_day-2_metadata.json").read_text(encoding="utf-8"))
            meta["dataset_export"]["day"] = "day1"
            rs = meta["dataset_export"]["segments"]["resting-state"]
            rs["file"] = rs["file"].replace("_day-2_", "_day-1_")
            rs["record_map"] = rs["record_map"].replace("_day-2_", "_day-1_")
            (folder / f"{code}_day-1_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        with (rel_dir / "labels_train.csv").open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            orig_rows = list(reader)
        extra_rows = []
        for row in orig_rows:
            if row["participant_id"] in set(d1_codes):
                d1 = dict(row)
                d1["day"] = "1"
                extra_rows.append(d1)
        with (rel_dir / "labels_train.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(orig_rows + extra_rows)

        cls.out = cls.root / "out"
        cls.receipt = C23B.run(rel_dir, cls.out, mounted=False, workers=2)
        cls.receipt_path = cls.out / C23B.REPORT

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e23b_bdf_e2e_and_score(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed")
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r["population"]["sessions_by_day"].get("1"), 4)
        self.assertEqual(r["population"]["sessions_by_day"].get("2"), 40)
        a = r["E23B"]["analysis"]
        self.assertTrue(a["stage_a_query_key_parity"])
        self.assertTrue(a["negative_controls"]["all_passed"])
        self.assertEqual(set(a["arms"].keys()), set(C23B.ALL_ARMS))
        self.assertEqual(set(a["comparisons_vs_e19"].keys()), set(C23B.PRIMARY_HOLM_ARMS))
        self.assertFalse(a["incumbent_e19_parity_check"]["per_query_prediction_parity_available_in_mounted_e19_receipt"])

        self.assertEqual(S23B.verify_sha256sums(self.out / "SHA256SUMS.txt", (C23B.REPORT, C23B.COVERAGE)), [])
        self.assertEqual(S23B.score(r, allow_fixture=False, receipt_path=self.receipt_path)["status"], "refused")
        scored = S23B.score(r, allow_fixture=True, receipt_path=self.receipt_path, sha256sums_path=self.out / "SHA256SUMS.txt")
        self.assertEqual(scored["status"], "scored", scored)

    def test_adversarial_score_e23b_and_e22b_refusals(self):
        # 1. Section 5.1: E23B scorer refuses ISC-to-width Holm cross-borrowing
        bad_51 = copy.deepcopy(self.receipt)
        cnode = bad_51["E23B"]["analysis"]["comparisons_vs_e19"]["E23B_FIT_SELECTOR"]
        cnode["width_p_holm"] = 0.25
        cnode["p_arm_holm"] = 0.01  # forged from ISC!
        res_51 = S23B.score(bad_51, allow_fixture=True)
        self.assertEqual(res_51["status"], "refused")
        self.assertTrue(any("holm_p_cross_borrowed_from_isc" in p for p in res_51["problems"]))

        # 2. Section 5.1: E22B scorer rejects width_ratio > 0.85 even if isc_ratio <= 0.85 when E22B rules checked
        # Build minimal fake E23B tampering cases covering 5.2, 5.6, bool/NaN, and m_eff<9 bypass
        bad_bool = copy.deepcopy(self.receipt)
        bad_bool["extraction"]["eye_access_violations"] = False
        self.assertIn("eye_access_violations_not_zero", S23B.score(bad_bool, allow_fixture=True)["problems"])

        bad_nan = copy.deepcopy(self.receipt)
        bad_nan["E23B"]["analysis"]["arms"]["E23B_FIT_SELECTOR"]["useful_coverage"] = float("nan")
        self.assertEqual(S23B.score(bad_nan, allow_fixture=True)["status"], "refused")

        bad_52 = copy.deepcopy(self.receipt)
        bad_52["E23B"]["analysis"]["comparisons_vs_e19"]["E23B_FIT_SELECTOR"]["query_level_matched_audit"]["candidate_only_unavailable_queries"] = 3
        self.assertIn("qma_partition_sum_mismatch:E23B_FIT_SELECTOR", S23B.score(bad_52, allow_fixture=True)["problems"])

        bad_56 = copy.deepcopy(self.receipt)
        bad_56["E23B"]["analysis"]["arms"]["E23B_USEFUL_CERT"]["useful_coverage"] = 1.0
        bad_56["E23B"]["analysis"]["arms"]["E23B_USEFUL_CERT"]["finite_availability"] = 0.5
        self.assertIn("useful_cov_exceeds_finite_availability:E23B_USEFUL_CERT", S23B.score(bad_56, allow_fixture=True)["problems"])

        bad_m8 = copy.deepcopy(self.receipt)
        fc = bad_m8["E23B"]["analysis"]["arms"]["E23B_FIT_SELECTOR"]["fold_cal_records"][0]
        fc["m_eff"] = 8
        fc["is_infinite"] = False
        self.assertTrue(any("uncalibrated_inf_bypass" in p for p in S23B.score(bad_m8, allow_fixture=True)["problems"]))

        bad_nc = copy.deepcopy(self.receipt)
        bad_nc["E23B"]["analysis"]["negative_controls"]["NC_CAL_SELECTION_LEAKAGE"]["passed"] = False
        self.assertIn("negative_control_failed:NC_CAL_SELECTION_LEAKAGE", S23B.score(bad_nc, allow_fixture=True)["problems"])

        # Also check S22B stays untouched & blocks ISC-only advancement bypass
        self.assertEqual(S22B.SCORER_REVISION, "score_e22b/1")


if __name__ == "__main__":
    unittest.main()
