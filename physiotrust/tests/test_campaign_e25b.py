"""Comprehensive E25-B test suite verifying Referee P0-A through P0-H, MILP frontier, Latency, and BDF E2E."""
from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import benchmark_latency_e25b as BL25B
from physiotrust import campaign_e13 as C13
from physiotrust import campaign_e25b as C25B
from physiotrust import campaign_e6_e7 as C67
from physiotrust import engine as E
from physiotrust import evidence_engine_e25b as EE25B
from physiotrust import experiment_designer_api as EDA
from physiotrust import milp_frontier_e25b as MF
from physiotrust import score_e25b as S25B
from physiotrust.synthetic_raw import write_release


def _synthetic_day_frame(n_people: int = 36, seed: int = 20261205) -> pd.DataFrame:
    return BL25B._make_synthetic_frame(n_people=n_people, seed=seed)


class UnitsP0AToHE25B(unittest.TestCase):
    def test_p0_abc_typed_saturation_and_exhaustive_loo(self) -> None:
        bags_sat = {f"B{i}": ([3.0 if i == 0 else float(i + 1) * 0.05] if i < 10 else [math.inf]) for i in range(19)}
        res_sat = C25B.calibrate_capped_nested_bags_e25b(bags_sat, saturate_on_f_lt_k=True)
        self.assertEqual(res_sat["cal_state"], "SATURATED_AT_CMAX")
        self.assertEqual(res_sat["effective_threshold_tagged"], {"__physiotrust_saturated_finite__": True})
        self.assertIsNone(res_sat["effective_threshold"])
        self.assertAlmostEqual(float(res_sat["max_finite_cal_score_diagnostic"]), 3.0, places=9)
        # PZ-1: SATURATED_AT_CMAX covers any finite feasible score (3.0, 1e6) and strictly rejects +inf
        self.assertTrue(C25B.score_covered_by_calibration(3.0, res_sat))
        self.assertTrue(C25B.score_covered_by_calibration(1e6, res_sat))
        self.assertFalse(C25B.score_covered_by_calibration(math.inf, res_sat))
        self.assertFalse(C25B.score_covered_by_calibration(math.nan, res_sat))

        res_ref = C25B.calibrate_capped_nested_bags_e25b({f"B{i}": [math.inf] for i in range(19)}, saturate_on_f_lt_k=True)
        self.assertEqual(res_ref["cal_state"], "REFUSED_ALL_INFEASIBLE_CAL")
        self.assertTrue(res_ref["is_infinite"])
        self.assertFalse(C25B.score_covered_by_calibration(0.1, res_ref))

        res_m8 = C25B.calibrate_capped_nested_bags_e25b({f"B{i}": [0.2] for i in range(8)})
        self.assertEqual(res_m8["cal_state"], "REFUSED_INSUFFICIENT_M_EFF")
        self.assertTrue(res_m8["is_infinite"])
        self.assertFalse(C25B.score_covered_by_calibration(0.1, res_m8))

        loo = C25B.exhaustive_loo_theorem_check(m=11, delta=0.10)
        self.assertTrue(loo["all_passed"])
        self.assertTrue(all(loo["witnesses"].values()))
        # Verify exact F_all=1 edge case == 0.0 (k=11 <= m=11 -> (min(11,1)-1)/12 = 0.0)
        self.assertEqual(loo["rows"][1]["theoretical_bound"], 0.0)
        self.assertEqual(loo["rows"][1]["empirical_prob"], 0.0)

    def test_pz2_cal_held_eligibility_parity(self) -> None:
        # q0: empty req, q1: all-missing + sig=0 (PZ-2 witness!), q2: obs + sig[0]=0, q3: partial miss + sig[0]=0, q4: valid
        err = np.array([
            [0.5] * C25B.J,
            [np.nan] * C25B.J,
            [0.5] * C25B.J,
            [0.5] * C25B.J,
            [0.5] * C25B.J,
        ], dtype=float)
        err[3, 0] = np.nan
        sig = np.ones((5, C25B.J), dtype=float)
        sig[1, :] = 0.0  # All-missing AND invalid scale!
        sig[2, 0] = 0.0
        sig[3, 0] = 0.0
        req = np.ones((5, C25B.J), dtype=bool)
        req[0, :] = False
        sc = np.ones(C25B.J)
        u = np.ones(C25B.J)
        caps = np.full(C25B.J, 5.0)

        cal_res = C25B.compute_feasibility_scores_e25b(err, sig, sc, u, caps, req, missing_policy="observed_subset_explicit")
        sup_a = C25B._audit_support_prefix_strict(pd.DataFrame(), 5)
        held_res = C25B._eval_arm_session_e25b(err, sig, sc, 1.0, u, sup_a, caps_b=caps, req_mask=req)

        # R3-W1: q3's requested-but-unobserved coordinate has an invalid scale -> MEASUREMENT_INVALID_INF (was FINITE in R2)
        self.assertEqual(cal_res["statuses"], ["EXCLUDED_EMPTY_REQ", "EXCLUDED_ALL_MISSING", "MEASUREMENT_INVALID_INF", "MEASUREMENT_INVALID_INF", "FINITE"])
        self.assertEqual(cal_res["statuses"], held_res["statuses_obs_explicit"])
        np.testing.assert_array_equal(cal_res["eligible_mask"], held_res["eligible_obs_explicit"])
        # Both CAL score<=1.0 acceptance and HELD useful_joint agree identically on every row!
        cal_acc = [bool(math.isfinite(float(x)) and float(x) <= 1.0 + 1e-12) for x in cal_res["scores_raw"]]
        self.assertEqual(cal_acc, [bool(x) for x in held_res["useful_joint"]])

        strict_cal = C25B.compute_feasibility_scores_e25b(err, sig, sc, u, caps, req, missing_policy="strict_complete_required")
        strict_cal_acc = [bool(math.isfinite(float(x)) and float(x) <= 1.0 + 1e-12) for x in strict_cal["scores_raw"]]
        self.assertEqual(strict_cal_acc, [bool(x) for x in held_res["useful_joint_strict"]])

    def test_pz3_independent_budget_and_report_units_separation(self) -> None:
        err = np.full((3, C25B.J), 0.1, dtype=float)
        sig = np.ones((3, C25B.J), dtype=float)
        sc = np.ones(C25B.J, dtype=float)
        op_u = np.ones(C25B.J, dtype=float)
        sup_a = C25B._audit_support_prefix_strict(pd.DataFrame(), 5)

        # Invalid caps (declared width 10.0 > budget_W 2.0) MUST fail closed!
        bad_caps = np.full(C25B.J, 5.0)
        ok_bad, dec_w = C25B.validate_caps_budget(bad_caps, C25B.OMEGA_UNIFORM, 2.0)
        self.assertFalse(ok_bad)
        self.assertAlmostEqual(dec_w, 10.0, places=9)
        ev_bad = C25B._eval_arm_session_e25b(err, sig, sc, 1.0, op_u, sup_a, caps_b=bad_caps, saturate_cmax=True, budget_W=2.0)
        self.assertTrue(ev_bad["caps_budget_violation"])
        self.assertFalse(bool(np.any(ev_bad["within_budget"])))
        self.assertFalse(bool(np.any(ev_bad["useful_cert"])))
        self.assertTrue(bool(np.all(ev_bad["budget_infeasible"])))

        # Valid caps (2.0 <= 2.0) with large report_units=3.0 MUST stay within operational budget W=2.0!
        ok_caps = np.full(C25B.J, 1.0)
        rep_u = np.full(C25B.J, 3.0)
        ev_rep = C25B._eval_arm_session_e25b(err, sig, sc, 1.0, op_u, sup_a, caps_b=ok_caps, budget_W=2.0, report_units=rep_u)
        self.assertFalse(ev_rep["caps_budget_violation"])
        self.assertTrue(bool(np.all(ev_rep["within_budget"])))
        self.assertTrue(np.allclose(ev_rep["op_declared_wid_q"], 2.0))
        self.assertTrue(np.allclose(ev_rep["wid_q"], 6.0))

    def test_priority3_experiment_designer_api(self) -> None:
        out = EDA.run_demo_and_self_check(assert_all=True)
        self.assertEqual(len(out), 9)
        designer = EDA.IntelligentExperimentDesigner()
        # Verify E25B_MILP_CAPPED_NESTED outside primary Holm is refused for MEASURED_ACQUISITION_IMPROVEMENT
        milp_claim = designer.evaluate(EDA.ExperimentDesignRequest(
            request_kind="acquisition_claim",
            verified_scoring_receipt={
                "status": "scored", "mode": "organizer_mount", "decision": "PROMOTE_TO_CHAMPION",
                "scorer_revision": S25B.SCORER_REVISION, "selected_arm": "E25B_MILP_CAPPED_NESTED", "problems": [],
            },
        ))
        self.assertEqual(milp_claim.category, EDA.EvidenceCategory.REFUSED_DECISION)
        self.assertFalse(milp_claim.unconditional_per_person_guarantee)

    def test_p0_d_missingness_never_zero_or_vacuous_true(self) -> None:
        err = np.array([
            [0.5] * C25B.J,      # q0: req_mask empty -> EXCLUDED / STRICT_INF
            [np.nan] * C25B.J,   # q1: all-missing target -> EXCLUDED / STRICT_INF
            [0.5] * C25B.J,      # q2: invalid/zero scale -> +inf
            [0.5] * C25B.J,      # q3: partial missing -> finite on observed, strict infeasible
        ], dtype=float)
        err[3, 0] = np.nan
        sig = np.ones((4, C25B.J), dtype=float)
        sig[2, 0] = 0.0
        req = np.ones((4, C25B.J), dtype=bool)
        req[0, :] = False
        sc = np.ones(C25B.J)
        u = np.ones(C25B.J)
        caps = np.full(C25B.J, 5.0)

        obs_res = C25B.compute_feasibility_scores_e25b(err, sig, sc, u, caps, req, missing_policy="observed_subset_explicit")
        self.assertEqual(obs_res["statuses"][0], "EXCLUDED_EMPTY_REQ")
        self.assertEqual(obs_res["statuses"][1], "EXCLUDED_ALL_MISSING")
        self.assertEqual(obs_res["statuses"][2], "MEASUREMENT_INVALID_INF")
        self.assertEqual(obs_res["statuses"][3], "FINITE")
        self.assertTrue(math.isinf(float(obs_res["scores_raw"][2])))
        self.assertTrue(math.isnan(float(obs_res["scores_raw"][0])))
        self.assertTrue(math.isnan(float(obs_res["scores_raw"][1])))

        strict_res = C25B.compute_feasibility_scores_e25b(err, sig, sc, u, caps, req, missing_policy="strict_complete_required")
        self.assertTrue(all(math.isinf(float(x)) for x in strict_res["scores_raw"]))

        sup_a = C25B._audit_support_prefix_strict(pd.DataFrame(), 5)
        ev = C25B._eval_arm_session_e25b(err, sig, sc, 1.0, u, sup_a, caps_b=caps, req_mask=req)
        self.assertFalse(bool(ev["formal_joint"][0]))
        self.assertFalse(bool(ev["formal_joint"][1]))
        self.assertFalse(bool(ev["formal_joint"][2]))
        self.assertTrue(bool(ev["useful_joint"][3]))
        self.assertFalse(bool(ev["useful_joint_strict"][3]))

    def test_p0_g_fixed_declared_denominator_budget_invariant(self) -> None:
        rng = np.random.default_rng(7)
        err = np.abs(rng.normal(0.0, 0.5, size=(6, C25B.J)))
        sig = np.ones((6, C25B.J), dtype=float)
        sc = np.linspace(0.5, 5.0, C25B.J)
        u = np.ones(C25B.J)
        caps = np.full(C25B.J, 2.0)
        W_fit = float(2.0 * np.sum(C25B.OMEGA_UNIFORM * caps))
        req = np.zeros((6, C25B.J), dtype=bool)
        req[:, [1, 9]] = True  # [1, 9] subset witness!
        sup_a = C25B._audit_support_prefix_strict(pd.DataFrame(), 5)
        ev = C25B._eval_arm_session_e25b(err, sig, sc, 2.0, u, sup_a, caps_b=caps, req_mask=req, budget_W=W_fit)
        self.assertTrue(np.all(ev["wid_q"] <= W_fit + 1e-9))
        self.assertTrue(np.allclose(ev["missing_coord_weight_share_q"], 0.8))

    def test_p0_f_outer_cal_perturbation_fit_invariance(self) -> None:
        df = _synthetic_day_frame(n_people=24, seed=20261205)
        pids = sorted(df["participant_id"].unique())
        fit = df[df["participant_id"].isin(pids[:16])].copy()
        cal_ = df[df["participant_id"].isin(pids[16:])].copy()
        inv = C25B.audit_outer_cal_perturbation_fit_invariance(fit, cal_, E.config())
        self.assertTrue(inv["passed"])
        self.assertEqual(inv["max_abs_diff"], 0.0)

    def test_p0_h_evidence_engine_e25b_10_states(self) -> None:
        self.assertEqual(EE25B.min_indep_zero_failure_groups(0.90, 0.10), 22)
        self.assertEqual(EE25B.min_indep_zero_failure_groups(0.90, 0.05), 29)
        self.assertEqual(EE25B.min_indep_zero_failure_groups(0.90, 0.025), 36)
        out = EE25B.run_scenarios()
        self.assertTrue(out["all_10_states_covered"])
        m_e19 = out["scenarios"][0]
        self.assertEqual(m_e19["evidence_source"], "mounted_e19_47458157945")
        self.assertFalse(m_e19["pac_eligible"])
        self.assertEqual(m_e19["state"], "FORMAL_RANK_GUARANTEE_APPLICABLE")
        self.assertEqual(m_e19["aggregate_facts"]["pac_certified"], False)

    def test_milp_frontier_and_latency_benchmark(self) -> None:
        rng = np.random.default_rng(123)
        bags_err = [np.abs(rng.normal(0.0, 1.0, size=(5, C25B.J))) for _ in range(10)]
        bags_req = [np.ones((5, C25B.J), dtype=bool) for _ in range(10)]
        bags_obs = [np.ones((5, C25B.J), dtype=bool) for _ in range(10)]
        inv_6 = MF.solve_inverse_min_budget_milp(bags_err, bags_req, bags_obs, C25B.OMEGA_UNIFORM, 6)
        inv_9 = MF.solve_inverse_min_budget_milp(bags_err, bags_req, bags_obs, C25B.OMEGA_UNIFORM, 9)
        self.assertEqual(inv_6["highs_status"], 0)
        self.assertEqual(inv_9["highs_status"], 0)
        self.assertLessEqual(inv_6["min_budget_W"], inv_9["min_budget_W"] + 1e-6)
        fwd_9 = MF.solve_forward_milp_caps(bags_err, bags_req, bags_obs, C25B.OMEGA_UNIFORM, inv_9["min_budget_W"] + 1e-5)
        self.assertGreaterEqual(fwd_9["feasible_bags"], 9)

        bench = BL25B.run_benchmark(n_iters=25)
        self.assertEqual(len(bench["online_8_components"]), 8)
        self.assertEqual(len(bench["c2_causal_replay_k_1_to_10"]), 10)
        self.assertEqual(bench["target_dimensionality"]["canonical_physiotrust_J"], 10)


class EndToEndAndScorerE25B(unittest.TestCase):
    def test_e25b_bdf_e2e_score_and_p0e_fail_closed_refusals(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="e25b_t_"))
        try:
            rel_dir, out_dir = root / "release", root / "out"
            write_release(rel_dir, n_people=16, seed=42)
            # Duplicate 2 synthetic Day-2 participants to Day-1
            d1_codes = sorted(p.name for p in (rel_dir / "PREPROCESSED").iterdir() if p.is_dir())[:2]
            for code in d1_codes:
                folder = rel_dir / "PREPROCESSED" / code
                for sfx in ("_task-emotion-video_multimodal.bdf", "_task-emotion-video_multimodal.record_map", "_task-resting-state_multimodal.bdf", "_task-resting-state_multimodal.record_map"):
                    shutil.copyfile(folder / f"{code}_day-2{sfx}", folder / f"{code}_day-1{sfx}")
                meta = json.loads((folder / f"{code}_day-2_metadata.json").read_text(encoding="utf-8"))
                meta["dataset_export"]["day"] = "day1"
                rs = meta["dataset_export"]["segments"]["resting-state"]
                rs["file"] = rs["file"].replace("_day-2_", "_day-1_")
                rs["record_map"] = rs["record_map"].replace("_day-2_", "_day-1_")
                (folder / f"{code}_day-1_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            with (rel_dir / "labels_train.csv").open("r", newline="", encoding="utf-8") as fh:
                rdr = csv.DictReader(fh)
                fns = list(rdr.fieldnames or [])
                rows = list(rdr)
            ex = [dict(r, day="1") for r in rows if r["participant_id"] in set(d1_codes)]
            with (rel_dir / "labels_train.csv").open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=fns)
                wr.writeheader()
                wr.writerows(rows + ex)

            receipt = C25B.run(rel_dir, out_dir, mounted=False, workers=2)
            res = S25B.score(receipt, allow_fixture=True, receipt_path=out_dir / C25B.REPORT, sha256sums_path=out_dir / "SHA256SUMS.txt")
            self.assertEqual(res["status"], "scored", msg=f"SCORE={res} JOB={receipt.get('job_status')}")
            self.assertEqual(res["problems"], [])
            # Verify P0-F inside live analysis receipt
            self.assertTrue(receipt["E25B"]["analysis"]["negative_controls"]["all_passed"])

            self.assertEqual(receipt["E25B"]["analysis"]["primary_holm_family"], ["E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED"])

            # P0-E Fail-closed adversarial: forging advancement from formal_ci_lo >= 0.85 while useful_ci_lo < 0.85 MUST be refused!
            bad_useful = copy.deepcopy(receipt)
            arm_m = bad_useful["E25B"]["analysis"]["arms"]["E25B_SIMPLE_QUANTILE_CAPPED"]
            arm_m["session_fraction_formal_ge80_ci95"] = [0.95, 1.0]
            arm_m["session_fraction_useful_ge80_ci95"] = [0.40, 0.70]
            cmp_m = bad_useful["E25B"]["analysis"]["comparisons_vs_e19"]["E25B_SIMPLE_QUANTILE_CAPPED"]
            cmp_m["advancement_checks"]["useful_validity_ci_lo_ge_0p85"] = True
            cmp_m["advancement_checks"]["passed_all"] = True
            bad_useful["E25B"]["decision"]["decision"] = "PROVISIONALLY_STRONG_LOCAL_ONLY"
            bad_useful["E25B"]["decision"]["selected_arm"] = "E25B_SIMPLE_QUANTILE_CAPPED"
            bad_useful["decision"] = "PROVISIONALLY_STRONG_LOCAL_ONLY"
            bad_s = S25B.score(bad_useful, allow_fixture=True)
            self.assertEqual(bad_s["status"], "refused")

            # Legacy numeric __physiotrust_cmax__ scalar tag MUST be refused by score_e25b/2!
            bad_sat = copy.deepcopy(receipt)
            bad_sat["E25B"]["analysis"]["arms"]["SATURATION_MILP_CMAX"]["fold_cal_records"][0]["effective_threshold_tagged"] = {"__physiotrust_cmax__": 1.0}
            self.assertEqual(S25B.score(bad_sat, allow_fixture=True)["status"], "refused")

            # caps_budget_violations > 0 MUST be refused!
            bad_cap = copy.deepcopy(receipt)
            bad_cap["E25B"]["analysis"]["arms"]["E25B_SIMPLE_QUANTILE_CAPPED"]["caps_budget_violations"] = 1
            self.assertEqual(S25B.score(bad_cap, allow_fixture=True)["status"], "refused")

            # Bool-as-int rejection & forged Holm p-value rejection
            bad_bool = copy.deepcopy(receipt)
            bad_bool["extraction"]["eye_access_violations"] = False
            self.assertEqual(S25B.score(bad_bool, allow_fixture=True)["status"], "refused")

            bad_holm = copy.deepcopy(receipt)
            bad_holm["E25B"]["analysis"]["comparisons_vs_e19"]["E25B_SIMPLE_QUANTILE_CAPPED"]["width_p_holm"] = 0.000123
            self.assertEqual(S25B.score(bad_holm, allow_fixture=True)["status"], "refused")
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
