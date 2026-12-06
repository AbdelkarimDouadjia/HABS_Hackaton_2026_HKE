"""E25-B Revision 3 regression tests: reproduced witnesses W1-W4, simple-comparator gate and nexus_designer/1."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from physiotrust import campaign_e25b as C25B
from physiotrust import nexus_designer_api as NX
from physiotrust import receipt_contract as RC
from physiotrust import score_e25b as S25B

J = C25B.J


def _w1_record():
    """Ten requested coordinates; nine observed, valid and covered; one with missing outcome and invalid scale."""
    err = np.full((1, J), 0.5)
    err[0, J - 1] = np.nan
    sig = np.ones((1, J))
    sig[0, J - 1] = np.nan
    return C25B._eval_arm_session_e25b(
        err, sig, np.ones(J), 2.0, np.ones(J), {}, ["k0"], caps_b=np.full(J, 10.0), budget_W=1e6,
        report_units=np.ones(J), effective_threshold_tagged=2.0, cal_state="FINITE_RANK_Q",
    )


class W1UsefulCertificate(unittest.TestCase):
    def test_observed_subset_cannot_manufacture_certificate(self):
        rec = _w1_record()
        self.assertFalse(bool(rec["useful_cert"][0]))
        self.assertFalse(bool(rec["useful_joint"][0]))
        self.assertFalse(bool(rec["useful_joint_strict"][0]))
        self.assertTrue(np.isnan(rec["wid_q"][0]))

    def test_decomposition_counts_abstention_not_useful(self):
        rec = _w1_record()
        self.assertEqual(int(rec["useful_cell"].sum()), 0)
        self.assertEqual(int(rec["abst_cell"].sum()), J - 1)
        self.assertEqual(int(rec["stat_miscov_cell"].sum()), 0)

    def test_cal_and_held_agree_on_invalid_requested_scale(self):
        rec = _w1_record()
        self.assertEqual(rec["statuses_obs_explicit"], ["MEASUREMENT_INVALID_INF"])
        self.assertFalse(bool(rec["formal_joint"][0]))
        err = np.full((1, J), 0.5); err[0, J - 1] = np.nan
        sig = np.ones((1, J)); sig[0, J - 1] = np.nan
        cal = C25B.compute_feasibility_scores_e25b(err, sig, np.ones(J), np.ones(J), np.full(J, 10.0))
        self.assertEqual(cal["statuses"], ["MEASUREMENT_INVALID_INF"])
        self.assertTrue(np.isposinf(cal["scores_raw"][0]))

    def test_useful_implies_certificate_and_finite_width(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            err = np.abs(rng.normal(size=(6, J)))
            sig = np.abs(rng.normal(1.0, 0.3, size=(6, J)))
            err[rng.random((6, J)) < 0.15] = np.nan
            sig[rng.random((6, J)) < 0.10] = np.nan
            rec = C25B._eval_arm_session_e25b(
                err, sig, np.ones(J), 2.0, np.ones(J), {}, None, caps_b=np.full(J, 3.0), budget_W=float(rng.uniform(1, 8)),
                report_units=np.ones(J), effective_threshold_tagged=2.0, cal_state="FINITE_RANK_Q",
            )
            uj = rec["useful_joint"]
            self.assertTrue(np.all(rec["useful_cert"][uj]))
            self.assertTrue(np.all(np.isfinite(rec["wid_q"][uj])))


class W2PairedEfficiencyMask(unittest.TestCase):
    def test_identity_bootstrap_equals_point(self):
        st = C25B._paired_efficiency_stats(np.array([0.0, 2.0, 2.0]), np.ones(3), np.tile(np.arange(3), (50, 1)))
        self.assertAlmostEqual(st["ratio"], 2.0)
        self.assertAlmostEqual(st["ci95"][0], 2.0)
        self.assertAlmostEqual(st["ci95"][1], 2.0)


class W3QueryKeyEquality(unittest.TestCase):
    def test_unequal_key_sets_flagged(self):
        fin = np.ones(J, bool)
        cv = {"q_wid_map": {"a": 1.0, "b": 1.0}, "q_coord_fin_map": {"a": fin, "b": fin}, "wid": np.array([1.0])}
        bv = {"q_wid_map": {"a": 2.0, "c": 2.0}, "q_coord_fin_map": {"a": fin, "c": fin}, "wid": np.array([2.0])}
        qa = C25B.build_query_level_matched_audit(cv, bv)
        self.assertFalse(qa["query_key_sets_exactly_equal"])
        self.assertEqual(qa["query_key_symmetric_difference_count"], 2)

    def test_equal_key_sets(self):
        fin = np.ones(J, bool)
        v = {"q_wid_map": {"a": 1.0}, "q_coord_fin_map": {"a": fin}, "wid": np.array([1.0])}
        self.assertTrue(C25B.build_query_level_matched_audit(v, v)["query_key_sets_exactly_equal"])


class W4ScorerMountedProvenance(unittest.TestCase):
    def test_mounted_scoring_does_not_raise_and_refuses_bad_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            rp, pp = Path(td) / "receipt.json", Path(td) / "prov.json"
            receipt = {"campaign": "E25B", "mode": "organizer_mount", "job_status": "completed",
                       "contract_version": RC.CONTRACT_VERSION, "provenance_version": RC.PROVENANCE_VERSION,
                       "E25B": {"analysis": {}}}
            rp.write_text(json.dumps(receipt), encoding="utf-8")
            pp.write_text(json.dumps({"schema_version": "wrong"}), encoding="utf-8")
            res = S25B.score(receipt, provenance_path=pp, receipt_path=rp)  # R2 raised TypeError here
            self.assertEqual(res["status"], "refused")

    def test_receipt_carries_top_level_code_sha256(self):
        import inspect
        self.assertIn('"code_sha256": manifest["sha256"]', inspect.getsource(C25B.run))


class ScorerHardening(unittest.TestCase):
    def _amend(self, ratio=0.5, keys_equal=True, n_diff=0):
        cmps = {f"{p}__vs__{s}": {"width_ratio": {"ratio": ratio},
                                  "query_level_matched_audit": {"query_key_sets_exactly_equal": keys_equal,
                                                                "query_key_symmetric_difference_count": n_diff}}
                for p in C25B.PRIMARY_HOLM_ARMS for s in C25B.SIMPLE_COMPARATOR_ARMS}
        arm = {"session_fraction_useful_ge80_ci95": [0.9, 1.0], "finite_availability": 1.0, "min_m_eff": 20,
               "worst_modality_cov": 0.95, "caps_budget_violations": 0, "wid": 9.0}
        arms = {s: arm for s in C25B.SIMPLE_COMPARATOR_ARMS}
        valid = {s: True for s in C25B.SIMPLE_COMPARATOR_ARMS}
        return arms, {"comparisons": cmps, "simple_comparator_valid": valid}

    def test_gate_accepts_well_formed(self):
        arms, am = self._amend()
        self.assertTrue(S25B._recompute_simple_gate("LAGRANGIAN_CAPPED", arms, am, 0.94))

    def test_gate_rejects_string_or_bool_ratio(self):
        for bad in ("0.5", True):
            arms, am = self._amend(ratio=bad)
            self.assertFalse(S25B._recompute_simple_gate("LAGRANGIAN_CAPPED", arms, am, 0.94))

    def test_gate_rejects_unequal_keys_and_extra_comparisons(self):
        arms, am = self._amend(keys_equal=True, n_diff=1)
        self.assertFalse(S25B._recompute_simple_gate("LAGRANGIAN_CAPPED", arms, am, 0.94))
        arms, am = self._amend()
        am["comparisons"]["EXTRA__vs__X"] = am["comparisons"][next(iter(am["comparisons"]))]
        self.assertFalse(S25B._recompute_simple_gate("LAGRANGIAN_CAPPED", arms, am, 0.94))

    def test_gate_rejects_tampered_validity(self):
        arms, am = self._amend()
        am["simple_comparator_valid"] = {s: False for s in C25B.SIMPLE_COMPARATOR_ARMS}
        self.assertFalse(S25B._recompute_simple_gate("LAGRANGIAN_CAPPED", arms, am, 0.94))

    def test_mounted_requires_sha256sums_and_identical_file(self):
        with tempfile.TemporaryDirectory() as td:
            rp, pp = Path(td) / "receipt.json", Path(td) / "prov.json"
            receipt = {"campaign": "E25B", "mode": "organizer_mount", "job_status": "completed", "E25B": {"analysis": {}}}
            rp.write_text(json.dumps({**receipt, "decision": "tampered"}), encoding="utf-8")
            pp.write_text("{}", encoding="utf-8")
            res = S25B.score(receipt, provenance_path=pp, receipt_path=rp)
            self.assertIn("mounted_requires_receipt_path_and_sha256sums", res["problems"])

    def test_min_m_eff_closed_form(self):
        r = NX.NexusDesigner().evaluate({"m_eff": 3, "feasible_bags_F_cal": 3, "target_assurance": 0.9999})
        self.assertEqual(r["state"], "INSUFFICIENT_CALIBRATION")
        need = r["details"]["min_m_eff_for_target"]
        self.assertLessEqual(__import__("math").ceil((need + 1) * 0.9999), need)
        self.assertGreater(__import__("math").ceil(need * 0.9999), need - 1)
        self.assertEqual(NX.NexusDesigner().evaluate({"m_eff": 3, "feasible_bags_F_cal": 3})["details"]["min_m_eff_for_target"], 9)


class SimpleComparatorGate(unittest.TestCase):
    def _arm(self, wid, ci_lo=0.9):
        return {"session_fraction_useful_ge80_ci95": [ci_lo, 1.0], "finite_availability": 1.0, "min_m_eff": 20,
                "worst_modality_cov": 0.95, "caps_budget_violations": 0, "wid": wid}

    def test_valid_narrower_simple_blocks_primary(self):
        valid = {s: C25B.simple_comparator_valid(self._arm(9.0), 0.94) for s in C25B.SIMPLE_COMPARATOR_ARMS}
        cmps = {f"LAGRANGIAN_CAPPED__vs__{s}": {"width_ratio": {"ratio": 399.0}} for s in C25B.SIMPLE_COMPARATOR_ARMS}
        self.assertFalse(C25B.not_wider_than_valid_simple("LAGRANGIAN_CAPPED", cmps, valid))

    def test_invalid_simple_does_not_bind(self):
        valid = {s: C25B.simple_comparator_valid(self._arm(9.0, ci_lo=0.5), 0.94) for s in C25B.SIMPLE_COMPARATOR_ARMS}
        cmps = {f"LAGRANGIAN_CAPPED__vs__{s}": {"width_ratio": {"ratio": 399.0}} for s in C25B.SIMPLE_COMPARATOR_ARMS}
        self.assertTrue(C25B.not_wider_than_valid_simple("LAGRANGIAN_CAPPED", cmps, valid))


class NexusDesignerContract(unittest.TestCase):
    d = NX.NexusDesigner()

    def st(self, req):
        return self.d.evaluate(req)

    def test_injected_receipt_dict_rejected(self):
        r = self.st({"request_kind": "assurance_claim", "verified_scoring_receipt": {"status": "scored", "mode": "organizer_mount",
                     "decision": "PROMOTE_TO_CHAMPION", "code_manifest_sha256": "ok", "problems": []}})
        self.assertEqual(r["state"], "UNSUPPORTED_REQUEST")
        self.assertIn("unknown_fields", r["reasons"])

    def test_unregistered_evidence_refused(self):
        self.assertEqual(self.st({"request_kind": "assurance_claim", "evidence_id": "x"})["state"], "UNSUPPORTED_REQUEST")

    def test_registered_fixture_or_fake_receipt_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name, body in (("r.json", {"campaign": "E25B", "mode": "synthetic_fixture"}), ("p.json", {}), ("s.txt", "")):
                (p / name).write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
            reg = NX.EvidenceRegistry({"fx": NX.EvidenceEntry("E25B", p / "r.json", p / "p.json", p / "s.txt")}, p)
            r = NX.NexusDesigner(reg).evaluate({"request_kind": "assurance_claim", "evidence_id": "fx"})
            self.assertEqual(r["state"], "UNSUPPORTED_REQUEST")
            self.assertIn("evidence_not_verified", r["reasons"])

    def test_acquisition_states(self):
        self.assertEqual(self.st({"request_kind": "acquisition_claim"})["state"], "UNSUPPORTED_REQUEST")
        r = self.st({"request_kind": "acquisition_plan", "m_eff": 26, "feasible_bags_F_cal": 26})
        self.assertEqual(r["state"], "ACQUISITION_RECOMMENDATION_UNPROVEN")
        self.assertFalse(r["measured"])

    def test_bound_is_diagnostic_and_pac_never_from_count(self):
        r = self.st({"request_kind": "design_feasibility", "m_eff": 30, "feasible_bags_F_cal": 30})
        self.assertEqual(r["state"], "HYPOTHETICAL_DESIGN_FEASIBILITY")
        self.assertFalse(r["pac_certified"])
        self.assertIn("diagnostic_calibration_plugin_bound", r["details"])
        self.assertNotIn("finite_guarantee_bound", r["details"])

    def test_malformed_requests(self):
        bad = [
            {"requested_modalities": ["EMG"]}, {"requested_modalities": ["EEG", "EEG"]}, {"requested_modalities": []},
            {"omega": [0.2] * J, "m_eff": 26, "feasible_bags_F_cal": 26}, {"omega": [0.1] * (J - 1)},
            {"caps_b": [1.0] * J}, {"caps_b": [-1.0] * J, "budget_W": 5.0}, {"m_eff": 5, "feasible_bags_F_cal": 6},
            {"target_assurance": 1.0}, {"target_assurance": True}, {"request_kind": "nope"}, {"contract": "other"}, [],
        ]
        for b in bad:
            self.assertEqual(self.st(b)["state"], "UNSUPPORTED_REQUEST", b)

    def test_sensor_and_calibration_states(self):
        self.assertEqual(self.st({"requested_modalities": ["EEG", "EDA"], "available_modalities": ["EEG"]})["state"], "SENSOR_AVAILABILITY_GATED")
        self.assertEqual(self.st({"m_eff": 8, "feasible_bags_F_cal": 8})["state"], "INSUFFICIENT_CALIBRATION")
        self.assertEqual(self.st({"m_eff": 26, "feasible_bags_F_cal": 0})["state"], "INSUFFICIENT_CALIBRATION")

    def test_verified_acquisition_unreachable_in_demo(self):
        states = {c["decision"]["state"] for c in NX.demo()["cases"].values()}
        self.assertNotIn("VERIFIED_ACQUISITION_IMPROVEMENT", states)
        self.assertNotIn("MEASURED_ASSURANCE_IMPROVEMENT", states)


if __name__ == "__main__":
    unittest.main()
