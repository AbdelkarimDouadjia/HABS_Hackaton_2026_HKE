"""Adversarial, Mathematical, P0 Witness, and Fast End-to-End Tests for Campaign E24-B."""
from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e22b as C22B
from physiotrust import campaign_e23b as C23B
from physiotrust import campaign_e24b as C24B
from physiotrust import engine as E
from physiotrust import evidence_engine_neon as EEN
from physiotrust import score_e24b as S24B
from physiotrust.synthetic import cohort as synthetic_cohort
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")


class UnitsAndWitnessesE24B(unittest.TestCase):
    def test_p0_6_1_unit_consistency_witness_c22b_c23b_c24b(self):
        # Exact witness: err=1.5, sig=1.0, scale=1.0, q_cal=1.0, units=2.0 -> true u_e=3.0 > hw=2.0 (NOT covered!)
        err = np.full((5, C24B.J), 1.5, dtype=float)
        sig = np.ones((5, C24B.J), dtype=float)
        sc = np.ones(C24B.J, dtype=float)
        units = np.full(C24B.J, 2.0, dtype=float)

        sup_df_22 = pd.DataFrame({"order": [1], **{t: [1.0] for t in E.TARGETS}})
        sa22 = C22B._audit_support_prefix(sup_df_22, 5)
        r22 = C22B._eval_arm_session(err, sig, sc, 1.0, units, sa22)
        self.assertEqual(r22["n_covered_queries"], 0)  # C22B clean: u_e=3.0 > hw=2.0

        sa23 = C23B._audit_support_prefix_strict(pd.DataFrame(), 5)
        r23 = C23B._eval_arm_session(err, sig, sc, 1.0, units, sa23)
        self.assertTrue(bool(np.all(r23["formal_joint"])))  # Historical C23B bug: 1.5 <= 2.0 falsely True!

        sa24 = C24B._audit_support_prefix_strict(pd.DataFrame(), 5)
        r24 = C24B._eval_arm_session(err, sig, sc, 1.0, units, sa24)
        self.assertFalse(bool(np.any(r24["formal_joint"])))  # E24B fixed: u_e=3.0 > hw=2.0 -> False!

    def test_p0_6_2_aggregation_parity_1_at_1_plus_3_at_9(self):
        # Participant 0: 1 query with wid=1.0 (hw=0.5); Participant 1: 3 queries with wid=9.0 (hw=4.5)
        sup_a = C24B._audit_support_prefix_strict(pd.DataFrame(), 5)
        u = np.ones(C24B.J)
        sc = np.ones(C24B.J)
        r0 = C24B._eval_arm_session(np.zeros((1, C24B.J)), np.full((1, C24B.J), 0.5), sc, 1.0, u, sup_a, ["P0:0"])
        r1 = C24B._eval_arm_session(np.zeros((3, C24B.J)), np.full((3, C24B.J), 4.5), sc, 1.0, u, sup_a, [f"P1:{i}" for i in range(3)])
        fc = [{"fold": 0, "m_eff": 12, "dedup_participants": 12, "q_tagged": 1.0, "is_infinite": False}]
        rng = np.random.default_rng(7)
        summ, _ = C24B._aggregate_arm([("P0", r0), ("P1", r1)], fc, rng.integers(0, 2, size=(20, 2)))
        self.assertAlmostEqual(summ["wid_participant_balanced"], 5.0, places=12)
        self.assertAlmostEqual(summ["wid_query_pooled"], 7.0, places=12)
        self.assertAlmostEqual(summ["wid_coordinate_balanced"], 7.0, places=12)
        self.assertAlmostEqual(summ["wid"], 5.0, places=12)

    def test_p0_6_4_prediction_time_eligibility_mask_invariance(self):
        nc = C24B.audit_future_mask_invariance_nc(seed=20261205)
        self.assertEqual(nc["hw_max_abs_diff"], 0.0)
        self.assertEqual(nc["cert_state_diff_count"], 0)
        self.assertTrue(nc["passed"])

    def test_p0_6_5_honest_inner_cal_plus_inf_handling(self):
        # 1. Small FIT (inner_cal < 9) -> explicit insufficient_inner_cal_m_eff (never empirical quantile substitution!)
        small_frame = synthetic_cohort(n_people=12, clips=10, seed=101)
        small_frame["cohort"] = "2"
        sel = C24B.select_policy_in_fit(small_frame, E.config(), np.ones(C24B.J))
        self.assertEqual(sel["selection_mode"], "insufficient_inner_cal_m_eff")
        self.assertEqual(sel["candidates"], {})

        # 2. Genuinely infinite scores at m_eff=10 (>=9) with saturate_on_f_lt_k=False -> stays +inf!
        bags_inf = {f"B{i}": ([0.5] * 5 if i < 5 else [math.inf] * 5) for i in range(10)}
        res_inf = C24B.calibrate_capped_nested_bags(bags_inf, saturate_on_f_lt_k=False)
        self.assertTrue(res_inf["is_infinite"])
        self.assertEqual(res_inf["status"], "FAMILY_CAP_INFEASIBLE")
        self.assertEqual(res_inf["feasible_bags_F"], 5)

    def test_p0_6_6_and_6_7_selective_refusal_and_endpoint_consistency(self):
        sup_a = C24B._audit_support_prefix_strict(pd.DataFrame(), 5)
        u = np.ones(C24B.J)
        sc = np.ones(C24B.J)
        err = np.full((4, C24B.J), 0.5)
        sig_b = np.ones((4, C24B.J))
        sig_c = np.vstack([np.ones((2, C24B.J)), np.full((2, C24B.J), np.nan)])
        fc = [{"fold": 0, "m_eff": 12, "dedup_participants": 12, "q_tagged": 2.0, "is_infinite": False}]
        recs_b = [(f"S_{p}", C24B._eval_arm_session(err, sig_b, sc, 2.0, u, sup_a, [f"S_{p}:{q}" for q in range(4)])) for p in range(10)]
        recs_c = [(f"S_{p}", C24B._eval_arm_session(err, sig_c, sc, 2.0, u, sup_a, [f"S_{p}:{q}" for q in range(4)])) for p in range(10)]
        rng = np.random.default_rng(13)
        boot = rng.integers(0, 10, size=(30, 10))
        sb, vb = C24B._aggregate_arm(recs_b, fc, boot)
        sc_s, vc = C24B._aggregate_arm(recs_c, fc, boot)
        cmp = C24B.build_matched_comparison(sc_s, sb, vc, vb, boot)
        self.assertFalse(cmp["matched_population_audit"]["selective_refusal_flag"])
        self.assertTrue(cmp["query_level_matched_audit"]["query_selective_refusal_flag"])
        self.assertEqual(cmp["query_level_matched_audit"]["candidate_only_unavailable_queries"], 20)

    def test_sec11_12_min_k_F_over_m1_all_9_edge_cases_and_uniform_witness(self):
        # 1. m = 0
        c1 = C24B.calibrate_capped_nested_bags({})
        self.assertTrue(c1["is_infinite"])
        self.assertEqual(c1["min_k_F_over_m1"], 0.0)
        # 2. m = 8, k = 9 (> m)
        c2 = C24B.calibrate_capped_nested_bags({f"B{i}": [1.0] * 5 for i in range(8)})
        self.assertTrue(c2["is_infinite"])
        self.assertEqual(c2["status"], "INSUFFICIENT_CAL_M_EFF")
        # 3. m = 9, k = 9, F = 9 -> 9/10 = 0.90
        c3 = C24B.calibrate_capped_nested_bags({f"B{i}": [float(i + 1)] * 5 for i in range(9)})
        self.assertFalse(c3["is_infinite"])
        self.assertAlmostEqual(c3["min_k_F_over_m1"], 0.90, places=12)
        # 4. m = 9, k = 9, F = 0 -> 0.0 FAMILY_CAP_INFEASIBLE
        c4 = C24B.calibrate_capped_nested_bags({f"B{i}": [math.inf] * 5 for i in range(9)})
        self.assertTrue(c4["is_infinite"])
        self.assertEqual(c4["status"], "FAMILY_CAP_INFEASIBLE")
        self.assertEqual(c4["min_k_F_over_m1"], 0.0)
        # 5. m = 19, k = 18, F = 10 -> SATURATED_AT_CMAX, min(k,F)/(m+1) = 10/20 = 0.50
        c5 = C24B.calibrate_capped_nested_bags({f"B{i}": ([1.0] * 5 if i < 10 else [math.inf] * 5) for i in range(19)})
        self.assertFalse(c5["is_infinite"])
        self.assertTrue(c5["saturated_at_cmax"])
        self.assertAlmostEqual(c5["min_k_F_over_m1"], 0.50, places=12)
        # 6. m = 19, k = 18, F = 18 (boundary F == k)
        c6 = C24B.calibrate_capped_nested_bags({f"B{i}": ([float(i + 1)] * 5 if i < 18 else [math.inf] * 5) for i in range(19)})
        self.assertFalse(c6["is_infinite"])
        self.assertFalse(c6["saturated_at_cmax"])
        self.assertAlmostEqual(c6["min_k_F_over_m1"], 18.0 / 20.0, places=12)
        # 7. m = 19, k = 18, F = 19
        c7 = C24B.calibrate_capped_nested_bags({f"B{i}": [float(i + 1)] * 5 for i in range(19)})
        self.assertFalse(c7["is_infinite"])
        self.assertAlmostEqual(c7["min_k_F_over_m1"], 18.0 / 20.0, places=12)
        # 8. Ties at boundary
        c8 = C24B.calibrate_capped_nested_bags({f"B{i}": [2.5] * 5 for i in range(19)})
        self.assertEqual(c8["q"], 2.5)
        # 9. Uniform[0, L] with p_inf=0.08: Capped-at-Cmax recovers ~0.87 vs Discard collapse ~0.35!
        rng = np.random.default_rng(20261205)
        m, delta, p_inf, n_mc = 19, 0.10, 0.08, 400
        cap_hits, disc_hits, cmax_hits = 0, 0, 0
        for _ in range(n_mc):
            vals = np.where(rng.random(m + 1) < p_inf, math.inf, rng.uniform(0.0, 1.0, size=m + 1))
            cal_v, new_v = vals[:m], float(vals[m])
            cal_fin = np.isfinite(cal_v)
            f_cnt = int(cal_fin.sum())
            k_req = math.ceil((m + 1) * (1.0 - delta))
            if f_cnt >= k_req:
                q_cap = float(np.sort(cal_v)[k_req - 1])
                cap_ok = math.isfinite(new_v) and (new_v <= q_cap)
                disc_ok = cap_ok
            else:
                cap_ok = math.isfinite(new_v)  # C_max saturation covers all finite new bags!
                disc_ok = False  # Discard rejects F < k!
            cmax_ok = math.isfinite(new_v)
            cap_hits += int(cap_ok)
            disc_hits += int(disc_ok)
            cmax_hits += int(cmax_ok)
        self.assertGreater(cap_hits / n_mc, 1.0 - delta - p_inf - 0.02)
        self.assertGreater(cap_hits / n_mc, disc_hits / n_mc + 0.20)
        self.assertGreaterEqual(cmax_hits / n_mc, cap_hits / n_mc)

    def test_evidence_engine_neon_all_8_states(self):
        doc = EEN.run_scenarios()
        self.assertTrue(doc["all_8_states_covered"])
        self.assertEqual(len(doc["scenarios"]), 8)


class FastEndToEndAndScorerE24B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        rel_dir = cls.root / "release"
        write_release(rel_dir, n_people=24, seed=42)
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
        cls.receipt = C24B.run(rel_dir, cls.out, mounted=False, workers=2)
        cls.receipt_path = cls.out / C24B.REPORT

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e24b_fast_bdf_e2e_and_score(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed")
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r["population"]["sessions_by_day"].get("1"), 4)
        self.assertEqual(r["population"]["sessions_by_day"].get("2"), 24)
        a = r["E24B"]["analysis"]
        self.assertTrue(a["stage_a_query_key_parity"])
        self.assertTrue(a["negative_controls"]["all_passed"])
        self.assertEqual(set(a["arms"].keys()), set(C24B.ALL_ARMS))
        self.assertEqual(S24B.verify_sha256sums(self.out / "SHA256SUMS.txt", (C24B.REPORT, C24B.COVERAGE)), [])

        self.assertEqual(S24B.score(r, allow_fixture=False, receipt_path=self.receipt_path)["status"], "refused")
        scored = S24B.score(r, allow_fixture=True, receipt_path=self.receipt_path, sha256sums_path=self.out / "SHA256SUMS.txt")
        self.assertEqual(scored["status"], "scored", scored)

    def test_p0_6_3_100pct_fail_closed_score_e24b_refusals(self):
        # 1. Forged passed_all=True & decision=PROVISIONALLY_STRONG_LOCAL_ONLY when recomputed checks fail
        bad_forged = copy.deepcopy(self.receipt)
        bad_forged["E24B"]["analysis"]["comparisons_vs_e19"]["E24B_CAPPED_NESTED"]["advancement_checks"]["passed_all"] = True
        bad_forged["E24B"]["decision"]["decision"] = "PROVISIONALLY_STRONG_LOCAL_ONLY"
        bad_forged["decision"] = "PROVISIONALLY_STRONG_LOCAL_ONLY"
        res_f = S24B.score(bad_forged, allow_fixture=True)
        self.assertEqual(res_f["status"], "refused")
        self.assertTrue(any("stored_advancement_checks_contradiction" in p for p in res_f["problems"]))

        # 2. Forged top-level decision alone (stored decision contradicts recomputed)
        bad_dec = copy.deepcopy(self.receipt)
        bad_dec["decision"] = "PROMOTE_TO_CHAMPION"
        res_d = S24B.score(bad_dec, allow_fixture=True)
        self.assertEqual(res_d["status"], "refused")
        self.assertIn("stored_decision_contradicts_recomputed_gates", res_d["problems"])

        # 3. Bool coercion, NaN, ISC cross-borrow, +inf bypass, NC_FUTURE_MASK_INVARIANCE tamper
        bad_bool = copy.deepcopy(self.receipt)
        bad_bool["extraction"]["eye_access_violations"] = False
        self.assertIn("eye_access_violations_not_zero", S24B.score(bad_bool, allow_fixture=True)["problems"])

        bad_nan = copy.deepcopy(self.receipt)
        bad_nan["E24B"]["analysis"]["arms"]["E24B_CAPPED_NESTED"]["useful_coverage"] = float("nan")
        self.assertEqual(S24B.score(bad_nan, allow_fixture=True)["status"], "refused")

        bad_isc = copy.deepcopy(self.receipt)
        bad_isc["E24B"]["analysis"]["comparisons_vs_e19"]["E24B_CAPPED_NESTED"]["p_arm_holm"] = 0.001
        bad_isc["E24B"]["analysis"]["comparisons_vs_e19"]["E24B_CAPPED_NESTED"]["width_p_holm"] = 0.5
        self.assertTrue(any("holm_p_cross_borrowed_from_isc" in p for p in S24B.score(bad_isc, allow_fixture=True)["problems"]))

        bad_nc5 = copy.deepcopy(self.receipt)
        bad_nc5["E24B"]["analysis"]["negative_controls"]["NC_FUTURE_MASK_INVARIANCE"]["passed"] = False
        self.assertIn("negative_control_failed:NC_FUTURE_MASK_INVARIANCE", S24B.score(bad_nc5, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
