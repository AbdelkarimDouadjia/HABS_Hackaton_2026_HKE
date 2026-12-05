"""Adversarial & End-to-End Tests for Campaign E22-B (FREEZE_E22B.md, Referee Findings 3.1-3.6 & Section 6).

Fixtures verify software mechanics, invariants, failure modes, and fail-closed scorer only.
Written with unittest.TestCase for compatibility with both pytest and python -m unittest.
"""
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
from scipy.stats import binomtest

from physiotrust import campaign_e13 as C13
from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e22b as C22B
from physiotrust import campaign_e6_e7 as C67
from physiotrust import engine as E
from physiotrust import receipt_contract as RC
from physiotrust import score_e22b as S22B
from physiotrust.method import session_models as sm
from physiotrust.raw import cohort_filter as C
from physiotrust.synthetic import cohort as synthetic_cohort
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


def _fake_mounted_exclusion() -> dict:
    return {
        "policy": C.POLICY_ID,
        "source_metadata_sha256": dict(C.PINNED_TABLES),
        "frozen_protection_proof_passed": True,
        "c1_recorded_codes_excluded": 113,
        "protected_codes_proved_excluded_in_local_audit": 36,
        "eligible_cohorts_after_metadata_filter": ["2", "3"],
    }


def _make_prov_doc(receipt_path: Path) -> dict:
    rec_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    return {
        "schema_version": RC.PROVENANCE_VERSION,
        "provenance_source": RC.TRUSTED_PROVENANCE_SOURCE,
        "campaign_id": "E22B",
        "execution_revision": "4b5306ddb1d23f747b119d7cf948e44d2c6a6996",
        "protocol_lf_sha256": S22B.PINNED_PROTOCOL_LF_SHA256,
        "code_sha256": C22B.code_manifest()["sha256"],
        "scorer_revision": S22B.SCORER_REVISION,
        "authorized_population_scope": RC.AUTHORIZED_POPULATION_SCOPE,
        "organizer_job_id": "habs-job-e22b-synth",
        "organizer_workflow_run_id": "20261205002",
        "required_stages_completed": True,
        "sha256sums_verified": True,
        "independent_validation_decision": "GO_TECHNICAL",
        "artifact_sha256": {"receipt": rec_sha},
    }


class UnitsAndFindingsE22B(unittest.TestCase):
    def test_finding_3_1_support_asymmetry_never_equates_nominal_5_with_usable_5(self):
        cols = list(E.TARGETS)
        rows = []
        # Only 3 valid rows inside orders 1..5 (order 2 missing, order 4 duplicated, order 5 all-NaN)
        for ord_val, fill in ((1, 1.0), (3, 1.5), (3, 2.0), (5, float("nan"))):
            row = {"order": ord_val}
            for idx_t, t in enumerate(cols):
                # Drop EDA on order 3 duplicate
                if ord_val == 3 and fill == 2.0 and t in C13.cal.TARGETS["EDA"]:
                    row[t] = float("nan")
                else:
                    row[t] = fill + 0.01 * idx_t
            rows.append(row)
        sup_df = pd.DataFrame(rows)
        sa = C22B._audit_support_prefix(sup_df, 5)
        self.assertEqual(sa["nominal_slots_consumed"], 5)
        self.assertEqual(sa["valid_support_rows"], 3)
        self.assertLess(sa["effective_calibration_info"], 1.0)
        self.assertEqual(sa["missing_support_slots"], 2)
        self.assertEqual(sa["repeated_support_orders"], 1)
        self.assertEqual(sa["valid_support_obs_by_modality"]["EDA"], 4)  # 2 coords x 2 finite rows
        self.assertEqual(sa["valid_support_obs_by_modality"]["EEG"], 12)  # 4 coords x 3 finite rows
        self.assertEqual(sa["policy_stopping_point"], 5)

    def test_finding_3_2_selective_inf_refusal_trap(self):
        n_p = 20
        e19_wids = np.array([2.0] * 10 + [100.0] * 10, dtype=float)
        cand_wids = np.array([2.0] * 10 + [np.nan] * 10, dtype=float)  # candidate abstains (+inf) on hard 10
        e19_vecs = {"wid": e19_wids, "isc": e19_wids * 1.1}
        cand_vecs = {"wid": cand_wids, "isc": cand_wids * 1.1}
        base_summ = {
            "finite_availability": 1.0,
            "finite_interval_availability_participant_balanced": 1.0,
            "useful_and_covered_rate_participant_balanced": 0.90,
            "useful_and_covered_rate": 0.90,
        }
        cand_summ = {
            "finite_availability": 0.50,
            "finite_interval_availability_participant_balanced": 0.50,
            "useful_and_covered_rate_participant_balanced": 0.45,
            "useful_and_covered_rate": 0.45,
        }
        rng = np.random.default_rng(20261205)
        boot_idx = rng.integers(0, n_p, size=(200, n_p))
        cmp = C22B.build_matched_comparison(cand_summ, base_summ, cand_vecs, e19_vecs, boot_idx)
        mpa = cmp["matched_population_audit"]
        self.assertEqual(mpa["all_eligible_participants"], 20)
        self.assertEqual(mpa["common_finite_participants"], 10)
        self.assertEqual(mpa["candidate_only_refusal_participants"], 10)
        self.assertEqual(mpa["baseline_only_refusal_participants"], 0)
        self.assertTrue(mpa["selective_refusal_flag"])
        self.assertFalse(mpa["stricter_no_selective_refusal"])
        # Matched ratio MUST be 2.0 / 2.0 == 1.0 (never naive 2.0 / 51.0 = 0.039!)
        self.assertAlmostEqual(cmp["width_ratio"]["ratio"], 1.0, places=9)
        self.assertEqual(cmp["width_ratio"]["valid_clusters"], 10)

    def test_finding_3_3_exact_c22b_vs_c19_stage_d_parity(self):
        frame = synthetic_cohort(n_people=24, clips=16, seed=404)
        frame["cohort"] = "2"
        a19 = C19.analyse(frame)
        a22b = C22B.analyse(frame, mounted=False)

        self.assertEqual(a22b["sessions"], a19["sessions"])
        self.assertEqual(a22b["queries"], a19["queries"])
        self.assertEqual(a22b["query_key_sha256"], a19["query_key_sha256"])

        sd19 = a19["Stage_D_session_fraction"]
        se19 = a19["Stage_E_usable_assurance"]
        e19_arm = a22b["arms"]["E19_INCUMBENT"]

        self.assertEqual(e19_arm["cal_effective_participants_by_fold"], sd19["cal_effective_participants_by_fold"])
        self.assertEqual(e19_arm["fold_thresholds_tagged"], sd19["any_finite_eligibility"]["primary_fold_thresholds_tagged"])
        self.assertAlmostEqual(e19_arm["session_fraction_ge80_rate"], sd19["any_finite_eligibility"]["session_fraction_ge80_rate"], places=12)
        self.assertAlmostEqual(e19_arm["finite_availability"], se19["finite_interval_availability"], places=12)
        self.assertAlmostEqual(e19_arm["useful_and_covered_rate"], se19["useful_and_covered_rate"], places=12)
        self.assertAlmostEqual(e19_arm["useful_and_covered_rate_participant_balanced"], se19["useful_and_covered_rate_participant_balanced"], places=12)
        self.assertAlmostEqual(e19_arm["wid"], sd19["summary"]["wid"], places=12)
        self.assertAlmostEqual(e19_arm["isc"], sd19["summary"]["isc"], places=12)
        self.assertAlmostEqual(e19_arm["mae"], sd19["summary"]["mae"], places=12)
        self.assertAlmostEqual(e19_arm["worst_modality_cov"], sd19["summary"]["worst_modality_cov"], places=12)
        for m in C22B.MODALITIES:
            self.assertAlmostEqual(e19_arm["cov_by_modality"][m], sd19["summary"][f"cov_{m}"], places=12)

        # Verify MOUNTED_E19_REFERENCE parity check logic
        ref = C22B.MOUNTED_E19_REFERENCE
        mock_arm = {
            "cal_effective_participants_by_fold": list(ref["cal_effective_participants_by_fold"]),
            "fold_thresholds_tagged": list(ref["fold_thresholds"]),
            "session_fraction_ge80_rate": ref["session_fraction_ge80_rate"],
            "wid": ref["wid"],
            "isc": ref["isc"],
            "worst_modality_cov": ref["worst_modality_cov"],
            "useful_and_covered_rate": ref["useful_and_covered_rate"],
            "useful_and_covered_rate_participant_balanced": ref["useful_and_covered_rate_participant_balanced"],
        }
        mock_meta = {"sessions": ref["sessions"], "queries": ref["queries"], "query_key_sha256": ref["query_key_sha256"]}
        self.assertTrue(C22B.check_incumbent_e19_parity(mock_arm, mock_meta, mounted=True)["passed"])
        bad_arm = dict(mock_arm, wid=ref["wid"] + 1e-4)
        self.assertFalse(C22B.check_incumbent_e19_parity(bad_arm, mock_meta, mounted=True)["passed"])

    def test_finding_3_4_four_tier_inference_and_binomtest(self):
        cases = [
            (0.75, [0.70, 0.80], "confidence_supported_ge_15pct"),
            (0.82, [0.74, 0.92], "point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct"),
            (0.91, [0.87, 0.95], "improvement_over_1p0_below_15pct_margin"),
            (0.98, [0.91, 1.05], "no_statistically_supported_improvement"),
        ]
        for ratio, ci, exp_tier in cases:
            self.assertEqual(C22B._classify_efficiency_tier(ratio, ci), exp_tier)

        rng = np.random.default_rng(77)
        n = 40
        den = np.full(n, 10.0)
        num = np.concatenate([np.full(32, 7.5), np.full(8, 9.2)])  # 40/40 < 1.0, 32/40 < 0.85
        boot_idx = rng.integers(0, n, size=(400, n))
        stats = C22B._paired_efficiency_stats(num, den, boot_idx)
        self.assertAlmostEqual(stats["exact_sign_test_p_vs_1p0"], float(binomtest(40, 40, 0.5, alternative="greater").pvalue), places=12)
        self.assertAlmostEqual(stats["exact_sign_test_p_vs_0p85"], float(binomtest(32, 40, 0.5, alternative="greater").pvalue), places=12)
        self.assertEqual(stats["tier"], "confidence_supported_ge_15pct")

    def test_finding_3_5_failure_decomposition_exact_identity_with_nan_and_inf(self):
        rng = np.random.default_rng(123)
        err = np.abs(rng.normal(0.0, 1.0, size=(20, C22B.J)))
        err[0, 0] = np.nan  # natural missingness
        err[1, 6] = np.nan
        sig = np.ones(C22B.J)
        scale = np.ones(C22B.J)
        sup_audit = {"nominal_slots_consumed": 5, "valid_support_rows": 5, "valid_support_obs_by_modality": {m: 5 for m in C22B.MODALITIES}, "valid_support_rows_by_modality": {m: 5 for m in C22B.MODALITIES}, "effective_calibration_info": 1.0, "missing_support_slots": 0, "repeated_support_orders": 0, "policy_stopping_point": 5}

        for q_cal in (1.5, math.inf):
            rec = C22B._eval_arm_session(err, sig, scale, q_cal, np.ones(C22B.J), sup_audit)
            summ, _ = C22B._aggregate_arm([("P1", rec)], [{"fold": 0, "m_eff": 15 if math.isfinite(q_cal) else 8, "dedup_participants": 15 if math.isfinite(q_cal) else 8, "q_tagged": RC.encode_unbounded(q_cal), "is_infinite": math.isinf(q_cal)}], np.empty((0, 0), dtype=int))
            for sec in ("coordinate_failure_decomposition", "modality_failure_decomposition"):
                for k, node in summ[sec].items():
                    self.assertAlmostEqual(node["finite_target_rate"] + node["natural_missing_rate"], 1.0, places=12, msg=(q_cal, sec, k))
                    self.assertAlmostEqual(
                        node["useful_coverage_rate"] + node["statistical_miscoverage_rate"] + node["measurement_or_inf_abstention_rate"],
                        1.0,
                        places=12,
                        msg=(q_cal, sec, k),
                    )
                    if math.isinf(q_cal):
                        self.assertEqual(node["measurement_or_inf_abstention_rate"], 1.0)
                        self.assertEqual(node["useful_coverage_rate"], 0.0)

    def test_finding_3_6_m17_cal_selection_vs_fit_selection_mc(self):
        """At m_eff=17: single FIT-selected policy holds >=0.90 at delta=0.10; 2-policy Bonferroni delta=0.05 abstains (+inf), and unadjusted CAL selection loses validity."""
        bags_17 = {f"C{i}": [float(i + 1)] for i in range(17)}
        self.assertFalse(C19.session_fraction_quantile(bags_17, epsilon=0.20, delta=0.10)["is_infinite"])
        # 2-policy Bonferroni requires delta/2 = 0.05 -> ceil((17+1)*0.95) = 18 > 17 -> MUST abstain +inf!
        self.assertTrue(C19.session_fraction_quantile(bags_17, epsilon=0.20, delta=0.05)["is_infinite"])

        rng = np.random.default_rng(20261205)
        n_trials = 300
        fit_pass = 0
        cal_sel_pass = 0
        for _ in range(n_trials):
            # Two competing policies with identical distributions across 17 CAL participants
            scores_p1 = rng.exponential(1.0, size=(17, 10))
            scores_p2 = rng.exponential(1.0, size=(17, 10))
            q1 = C19.session_fraction_quantile({f"C{i}": scores_p1[i].tolist() for i in range(17)}, epsilon=0.20, delta=0.10)["q"]
            q2 = C19.session_fraction_quantile({f"C{i}": scores_p2[i].tolist() for i in range(17)}, epsilon=0.20, delta=0.10)["q"]
            test_p1 = rng.exponential(1.0, size=10)
            test_p2 = rng.exponential(1.0, size=10)
            if float(np.mean(test_p1 <= q1)) + 1e-12 >= 0.80:
                fit_pass += 1
            # Naive post-hoc CAL selection picks whichever policy had smaller q_cal on CAL
            chosen_test, chosen_q = (test_p1, q1) if q1 <= q2 else (test_p2, q2)
            if float(np.mean(chosen_test <= chosen_q)) + 1e-12 >= 0.80:
                cal_sel_pass += 1
        self.assertGreaterEqual(fit_pass / n_trials, 0.86)
        self.assertLess(cal_sel_pass / n_trials, fit_pass / n_trials)

    def test_section_6_b_simple_quantile_box_vs_c1_skewed_slope(self):
        """Under a steep upper-tail cliff around 0.98, C1 shifts alpha->0.06 and beats B_SIMPLE_QUANTILE_BOX (alpha=0.02)."""
        rng = np.random.default_rng(909)
        n_fit, n_cal, n_held, q_len = 4000, 60, 150, 35

        def gen_skewed(n_rows: int) -> np.ndarray:
            e = np.empty((n_rows, C22B.J), dtype=float)
            e[:, 0:8] = rng.uniform(0.1, 1.2, size=(n_rows, 8))
            # Coordinates 8..9: 96.5% tight (<0.6), 3.5% huge spike (~18.0) -> cliff right at alpha=0.02!
            spike = rng.random((n_rows, 2)) < 0.035
            e[:, 8:10] = np.where(spike, 18.0 + rng.exponential(2.0, size=(n_rows, 2)), np.abs(rng.normal(0.0, 0.25, size=(n_rows, 2))))
            return e

        fit_e = gen_skewed(n_fit)
        sig = np.ones(C22B.J)
        c_fit = np.median(fit_e, axis=0)
        lag = C22B.solve_lagrangian_tail_weights(fit_e, sig, c_fit)
        simp = C22B.solve_simple_quantile_weights(fit_e, c_fit)
        w_c1 = np.asarray(lag["w_star"])
        w_simp = np.asarray(simp["w_simple"])
        # C1 shifts alpha[8:10] above uniform 0.02 toward 0.06
        self.assertGreater(float(np.mean(lag["alphas"][8:10])), 0.03)

        cal_s = [gen_skewed(q_len) for _ in range(n_cal)]
        held_s = [gen_skewed(q_len) for _ in range(n_held)]

        def eval_w(w_vec):
            sc = c_fit * w_vec
            bags = {f"C{i}": C19.joint_max_score(ec, sig, sc).tolist() for i, ec in enumerate(cal_s)}
            q_cal = C19.session_fraction_quantile(bags, epsilon=0.20, delta=0.10)["q"]
            hw = q_cal * sig * sc
            return float(np.mean(2.0 * hw)), float(np.mean([np.mean(2.0 * hw + 20.0 * np.maximum(0.0, eh - hw)) for eh in held_s]))

        wid_c1, isc_c1 = eval_w(w_c1)
        wid_simp, isc_simp = eval_w(w_simp)
        self.assertLess(wid_c1, wid_simp)
        self.assertLess(isc_c1, isc_simp)

    def test_fit_isolation_and_live_c2_prefix_invariance(self):
        audit = C22B.run_causal_perturbation_audit_e22b(seed=20261205)
        self.assertTrue(audit["all_invariant"])

        frame = synthetic_cohort(n_people=20, clips=16, seed=555)
        frame["cohort"] = "2"
        cfg = E.config()
        outer = sm.folds(frame, C22B.study.OUTER_FOLDS, "session-outer", cfg["seed"])
        f0 = sorted(outer.unique())[0]
        train, held = frame[outer != f0].copy(), frame[outer == f0].copy()
        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0].copy(), train[split == 0].copy()

        fp0 = C22B.fit_tail_and_stop_params(fit, cfg)
        rng = np.random.default_rng(77)
        frame_mut = frame.copy()
        for mask in (frame_mut.index.isin(cal_.index), frame_mut.index.isin(held.index)):
            for col in E.TARGETS:
                frame_mut.loc[mask, col] = rng.normal(25.0, 10.0, size=int(mask.sum()))
        fit_mut = frame_mut[outer != f0][split != 0]
        fp1 = C22B.fit_tail_and_stop_params(fit_mut, cfg)
        self.assertEqual(float(np.max(np.abs(fp0["w_star"] - fp1["w_star"]))), 0.0)
        self.assertEqual(float(np.max(np.abs(fp0["w_simple"] - fp1["w_simple"]))), 0.0)
        self.assertEqual(abs(float(fp0["tau_stop"]) - float(fp1["tau_stop"])), 0.0)

        pop, _, _, _ = C13.fit_fold(train, cfg)
        pop_s = C67.DayPopulation(fit, cfg, C22B.DAY)
        units = np.asarray(pop_s.scale, float) / np.asarray(pop.scale, float)
        residual_h, _ = pop_s.residualize(held)
        stim_h = pd.Series(True, index=held.index)
        sup_h, q_h = next(C67.day_sessions(held, stim_h, stim_h, True, target_day=C22B.DAY))
        q_h = q_h[residual_h.loc[q_h.index].notna().any(axis=1)]
        live_res = C22B.audit_live_c2_prefix_invariance(
            pop_s, sup_h, q_h, residual_h, fp0["tau"], fp0["tau_raw"], 10.0, 2.0, fp0["w_star"], fp0["c"], units
        )
        self.assertEqual(live_res["k_stop_diff"], 0)
        self.assertEqual(live_res["pred_max_abs_diff"], 0.0)
        self.assertEqual(live_res["half_width_max_abs_diff"], 0.0)
        self.assertTrue(live_res["passed"])


class EndToEndAndScorerE22B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        rel_dir = cls.root / "release"
        write_release(rel_dir, n_people=48, seed=42)
        # Add 4 Day-1 BDF triplets to verify multi-day Day-1/Day-2 isolation end-to-end
        extra_rows = []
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
        for row in orig_rows:
            if row["participant_id"] in set(d1_codes):
                d1 = dict(row)
                d1["day"] = "1"
                extra_rows.append(d1)
        with (rel_dir / "labels_train.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(orig_rows + extra_rows)

        cls.receipt = C22B.run(rel_dir, cls.root / "out", mounted=False, workers=2)
        cls.out = cls.root / "out"
        cls.receipt_path = cls.out / C22B.REPORT

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e22b_day1_day2_bdf_end_to_end_and_score(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r["population"]["sessions_by_day"].get("1"), 4)
        self.assertEqual(r["population"]["sessions_by_day"].get("2"), 48)
        a = r["E22B"]["analysis"]
        self.assertEqual(a["sessions"], 48)
        self.assertEqual(a["queries"], 240)
        self.assertTrue(a["stage_a_query_key_parity"])
        self.assertTrue(a["negative_controls"]["all_passed"])
        self.assertEqual(set(a["arms"].keys()), set(C22B.ALL_ARMS))
        self.assertIn("B_SIMPLE_QUANTILE_BOX_vs_E19", a["diagnostic_prior_art_comparisons"])
        self.assertIn("C1_vs_B_SIMPLE_QUANTILE_BOX", a["diagnostic_prior_art_comparisons"])
        self.assertIn("selection_safety_audit", a)

        txt = self.receipt_path.read_text(encoding="utf-8")
        self.assertNotIn("participant_id", txt)
        self.assertNotIn("P900", txt)
        self.assertEqual(S22B.verify_sha256sums(self.out / "SHA256SUMS.txt", (C22B.REPORT, C22B.COVERAGE)), [])

        self.assertEqual(S22B.score(r, allow_fixture=False, receipt_path=self.receipt_path)["status"], "refused")
        scored = S22B.score(r, allow_fixture=True, receipt_path=self.receipt_path)
        self.assertEqual(scored["status"], "scored", scored)
        self.assertIn(scored["decision"], ("PROVISIONALLY_STRONG_LOCAL_ONLY", "NEGATIVE_RESULT"))

    def test_adversarial_score_e22b_refusals(self):
        # 1. Bool coercion & NaN
        bad_bool = copy.deepcopy(self.receipt)
        bad_bool["extraction"]["eye_access_violations"] = False
        self.assertIn("eye_access_violations_not_zero", S22B.score(bad_bool, allow_fixture=True)["problems"])

        bad_nan = copy.deepcopy(self.receipt)
        bad_nan["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["cov"] = float("nan")
        self.assertEqual(S22B.score(bad_nan, allow_fixture=True)["status"], "refused")

        # 2. Failure-decomposition identity tampered (Finding 3.5)
        bad_dec = copy.deepcopy(self.receipt)
        bad_dec["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["modality_failure_decomposition"]["EDA"]["statistical_miscoverage_rate"] += 0.05
        res_dec = S22B.score(bad_dec, allow_fixture=True)
        self.assertEqual(res_dec["status"], "refused")
        self.assertTrue(any("decomposition_coverage_identity_violated" in p for p in res_dec["problems"]))

        # 3. Diagnostic prior-art comparator contaminated Holm family (Section 6)
        bad_diag = copy.deepcopy(self.receipt)
        bad_diag["E22B"]["analysis"]["diagnostic_prior_art_comparisons"]["B_SIMPLE_QUANTILE_BOX_vs_E19"]["p_arm_holm"] = 0.01
        res_diag = S22B.score(bad_diag, allow_fixture=True)
        self.assertEqual(res_diag["status"], "refused")
        self.assertTrue(any("diagnostic_comparator_contaminated_holm" in p for p in res_diag["problems"]))

        # 4. Selective refusal flag tampered (Finding 3.2)
        bad_sel = copy.deepcopy(self.receipt)
        mpa = bad_sel["E22B"]["analysis"]["comparisons_vs_e19"]["C1_LAGRANGIAN_TAIL_BOX"]["matched_population_audit"]
        mpa["candidate_only_refusal_participants"] = 2
        mpa["common_finite_participants"] -= 2
        res_sel = S22B.score(bad_sel, allow_fixture=True)
        self.assertEqual(res_sel["status"], "refused")
        self.assertTrue(any("selective_refusal_flag_mismatch" in p for p in res_sel["problems"]))

        # 5. Mounted mode without provenance & with mismatched E19 parity (Finding 3.3)
        mounted = copy.deepcopy(self.receipt)
        mounted["mode"] = "organizer_mount"
        mounted["cohort_exclusion"] = _fake_mounted_exclusion()
        mounted["E22B"]["analysis"]["sessions"] = S22B.HISTORICAL_E16_SESSIONS
        mounted["E22B"]["analysis"]["queries"] = S22B.HISTORICAL_E16_QUERIES
        mounted["E22B"]["analysis"]["query_key_sha256"] = S22B.HISTORICAL_E16_QUERY_SHA256
        ds = S22B.HISTORICAL_E16_SESSIONS - self.receipt["E22B"]["analysis"]["sessions"]
        dq = S22B.HISTORICAL_E16_QUERIES - self.receipt["E22B"]["analysis"]["queries"]
        mounted["E22B"]["analysis"]["fold_commitments"][0]["held_sessions"] += ds
        mounted["E22B"]["analysis"]["fold_commitments"][0]["held_queries"] += dq
        res_m = S22B.score(mounted, allow_fixture=False)
        self.assertEqual(res_m["status"], "refused")
        self.assertIn("missing_external_trusted_provenance", res_m["problems"])
        self.assertIn("incumbent_e19_mounted_parity_failed", res_m["problems"])

        # 6. Uncalibrated +inf bypass
        bad_inf = copy.deepcopy(self.receipt)
        fc0 = bad_inf["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["fold_cal_records"][0]
        fc0["m_eff"] = 8
        fc0["is_infinite"] = False
        fc0["q_tagged"] = 1.5
        bad_inf["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["cal_effective_participants_by_fold"][0] = 8
        bad_inf["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["min_m_eff"] = 8
        bad_inf["E22B"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["fold_thresholds_tagged"][0] = 1.5
        res_inf = S22B.score(bad_inf, allow_fixture=True)
        self.assertEqual(res_inf["status"], "refused")
        self.assertTrue(any("uncalibrated_inf_bypass" in p for p in res_inf["problems"]))

        # 7. Forged manifest hash
        bad_hash = copy.deepcopy(self.receipt)
        bad_hash["code_sha256"] = "0" * 64
        self.assertIn("provenance_mismatch:code_sha256", S22B.score(bad_hash, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
