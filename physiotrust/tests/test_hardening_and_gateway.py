"""Regression tests for Section 25 engine hardening and Section 26 Evidence-to-Decision Gateway (synthetic only)."""
from __future__ import annotations

import copy
import json
import threading
import unittest
import urllib.error
import urllib.request
import warnings
from http.server import ThreadingHTTPServer

import numpy as np
from threadpoolctl import threadpool_limits

from physiotrust import engine as E, gateway as G, server, synthetic as S

warnings.simplefilter("ignore")


class HardeningFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with threadpool_limits(limits=1):
            cls.train = S.cohort(n_people=16, clips=24, seed=21)
            cls.eng = E.Engine()
            cls.eng.fit(cls.train)
            cls.new = S.cohort(n_people=4, clips=24, seed=22, id_prefix="gw")
            cls.req = S.request_from(cls.new, "gw000", 5)


class ConfigToEvidenceBinding(HardeningFixture):
    def test_overridden_config_never_inherits_habs_evidence(self):
        with threadpool_limits(limits=1):
            alt = E.Engine(cfg={"seed": 999999})
            rep = alt.fit(self.train)
        self.assertFalse(rep["config_matches_frozen"])
        self.assertIn("seed", rep["config_overrides"])
        out = alt.predict(self.req)
        p = out["passport"]
        self.assertFalse(p["model"]["config_matches_frozen"])
        self.assertEqual(p["evidence_ids"], [])
        model_keys = ("point_prediction", "intervals", "session_ranking",
                      "caution_threshold_75th_percentile", "new_cohort")
        for key in model_keys:
            self.assertEqual(p["evidence_status"][key], "unverified_configuration", key)
        self.assertTrue(any("overrides frozen protocol" in w for w in out["warnings"]))

    def test_post_fit_cfg_mutation_also_invalidates_evidence_binding(self):
        eng = copy.deepcopy(self.eng)
        eng.cfg["rest_ridge"] = 99.0
        out = eng.predict(self.req)
        self.assertFalse(out["passport"]["model"]["config_matches_frozen"])
        self.assertIn("rest_ridge", out["passport"]["model"]["config_overrides"])
        self.assertEqual(out["passport"]["evidence_ids"], [])
        self.assertEqual(out["passport"]["evidence_status"]["intervals"], "unverified_configuration")

    def test_deleted_frozen_key_and_bool_mismatch_caught_by_config_overrides(self):
        self.assertTrue(len(E.config_overrides({})) > 0)
        cfg_del = E.config()
        del cfg_del["seed"]
        self.assertIn("seed", E.config_overrides(cfg_del))
        self.assertFalse(E._cfg_equal(1, True))
        self.assertFalse(E._cfg_equal(1.0, True))
        self.assertFalse(E._cfg_equal(0, False))
        eng = copy.deepcopy(self.eng)
        del eng.cfg["seed"]
        out = eng.predict(self.req)
        self.assertFalse(out["passport"]["model"]["config_matches_frozen"])
        self.assertIn("seed", out["passport"]["model"]["config_overrides"])
        self.assertEqual(out["passport"]["evidence_ids"], [])


class TransactionalFitIntegrity(HardeningFixture):
    def test_failed_initial_fit_leaves_engine_unfitted(self):
        eng = E.Engine()
        day1_only = self.train.assign(day=1)  # passes validate_training, fails calibration (0 Day-2 sessions)
        with self.assertRaises(E.EngineError) as cm:
            eng.fit(day1_only)
        self.assertEqual(cm.exception.code, "INSUFFICIENT_CALIBRATION")
        self.assertIsNone(eng.population)
        self.assertIsNone(eng.calibration)
        self.assertIsNone(eng.fit_report)
        with self.assertRaises(E.EngineError) as cm2:
            eng.predict(self.req)
        self.assertEqual(cm2.exception.code, "NOT_FITTED")

    def test_failed_refit_preserves_previous_valid_state(self):
        eng = copy.deepcopy(self.eng)
        before = json.dumps(eng.predict(self.req), allow_nan=False)
        prior_pop = eng.population
        prior_cal = eng.calibration
        prior_rep = eng.fit_report
        with self.assertRaises(E.EngineError) as cm:
            eng.fit(self.train.assign(day=1))
        self.assertEqual(cm.exception.code, "INSUFFICIENT_CALIBRATION")
        self.assertIs(eng.population, prior_pop)
        self.assertIs(eng.calibration, prior_cal)
        self.assertIs(eng.fit_report, prior_rep)
        after = json.dumps(eng.predict(self.req), allow_nan=False)
        self.assertEqual(before, after)


class StrictValidation(HardeningFixture):
    def refuse(self, req, code):
        with self.assertRaises(E.EngineError) as cm:
            self.eng.predict(req)
        self.assertEqual(cm.exception.code, code)

    def test_nested_forbidden_and_unexpected_fields(self):
        r = copy.deepcopy(self.req)
        self.refuse(dict(r, extra_field=123), "UNEXPECTED_FIELDS")
        q = copy.deepcopy(r)
        q["queries"][0]["unexpected_clip_key"] = "x"
        self.refuse(q, "UNEXPECTED_FIELDS")
        q = copy.deepcopy(r)
        q["queries"][0]["meta"] = {"eye_signal": 1.0}
        self.refuse(q, "EYE_DATA_REJECTED")
        q = copy.deepcopy(r)
        q["support"][0]["meta"] = {"subject_code": "X"}
        self.refuse(q, "IDENTIFIER_REJECTED")

    def test_timing_order_exposure_duration_booleans_and_duplicates(self):
        r = copy.deepcopy(self.req)
        self.refuse(dict(r, day=2.0), "UNSUPPORTED_CONFIGURATION")
        self.refuse(dict(r, day=True), "UNSUPPORTED_CONFIGURATION")
        self.refuse(dict(r, cohort="   "), "INVALID_COHORT")
        self.refuse(dict(r, cohort=123), "INVALID_COHORT")

        q = copy.deepcopy(r)
        q["support"][0]["start_s"] = float("nan")
        self.refuse(q, "NON_FINITE_TIMING")
        q = copy.deepcopy(r)
        q["queries"][0]["end_s"] = float("inf")
        self.refuse(q, "NON_FINITE_TIMING")
        q = copy.deepcopy(r)
        q["support"][0]["start_s"] = -1.0
        self.refuse(q, "INVALID_CHRONOLOGY")
        q = copy.deepcopy(r)
        q["support"][0]["duration"] = 0.0
        self.refuse(q, "INVALID_DURATION")
        q = copy.deepcopy(r)
        q["support"][0]["order"] = 1.5
        self.refuse(q, "INVALID_ORDER")
        q = copy.deepcopy(r)
        q["support"][0]["order"] = True
        self.refuse(q, "INVALID_ORDER")
        q = copy.deepcopy(r)
        q["support"][0]["exposure"] = 0
        self.refuse(q, "INVALID_EXPOSURE")
        q = copy.deepcopy(r)
        q["support"][0]["observed"]["rr_mad"] = True
        self.refuse(q, "INVALID_TARGET_VALUE")
        q = copy.deepcopy(r)
        q["rest"]["rest_rr_mad"] = False
        self.refuse(q, "INVALID_REST_VALUE")
        # Duplicate (video, exposure) within support clips
        q = copy.deepcopy(r)
        q["support"][1]["video"] = q["support"][0]["video"]
        self.refuse(q, "DUPLICATE_OBSERVATION")

    def test_training_validation_catches_nonfinite_timing_and_bad_duration(self):
        bad = self.train.copy()
        bad.loc[bad.index[0], "duration"] = 0.0
        with self.assertRaises(E.EngineError) as cm:
            E.validate_training(bad)
        self.assertEqual(cm.exception.code, "INVALID_DURATION")
        bad2 = self.train.copy()
        bad2.loc[bad2.index[0], "rest_rr_mad"] = float("inf")
        with self.assertRaises(E.EngineError) as cm2:
            E.validate_training(bad2)
        self.assertEqual(cm2.exception.code, "NON_FINITE_REST")
        bad3 = self.train.copy()
        bad3["day"] = 2.5
        with self.assertRaises(E.EngineError) as cm3:
            E.validate_training(bad3)
        self.assertEqual(cm3.exception.code, "INVALID_DAY")
        bad4 = self.train.copy()
        bad4.loc[bad4.index[0], "cohort"] = "   "
        with self.assertRaises(E.EngineError) as cm4:
            E.validate_training(bad4)
        self.assertEqual(cm4.exception.code, "INVALID_COHORT")
        bad5 = self.train.copy()
        bad5.loc[bad5.index[0], "cohort"] = np.nan
        with self.assertRaises(E.EngineError) as cm5:
            E.validate_training(bad5)
        self.assertEqual(cm5.exception.code, "INVALID_COHORT")

    def test_all_null_support_and_all_null_rest_handled_honestly(self):
        req_null_sup = copy.deepcopy(self.req)
        req_null_sup["support"] = [copy.deepcopy(self.req["support"][0])]
        req_null_sup["support"][0]["observed"] = {t: None for t in E.TARGETS}
        out = self.eng.predict(req_null_sup)
        self.assertEqual(out["budget"]["usable_support_clips"], 0)
        self.assertEqual(out["passport"]["inputs"]["usable_support_clips"], 0)
        self.assertTrue(any("zero finite target observations" in w for w in out["warnings"]))
        gw = G.EvidenceGateway(self.eng)
        dec_ref = gw.decide(req_null_sup, {"reject_missing_support": True, "max_calibration_percentile": 100.0})
        self.assertEqual(dec_ref["verdict"], "REFUSE")
        self.assertEqual(dec_ref["refusal"]["error"], "MISSING_SUPPORT_DISALLOWED")
        self.assertFalse(dec_ref["applicability"]["usable_support_present"])

        req_null_rest = copy.deepcopy(self.req)
        req_null_rest["rest"] = {k: None for k in E.REST}
        out_nr = self.eng.predict(req_null_rest)
        self.assertEqual(out_nr["rest"]["features_given"], [])
        self.assertTrue(any("no resting features" in w for w in out_nr["warnings"]))
        dec_nr = gw.decide(req_null_rest, {"reject_missing_rest": True})
        self.assertEqual(dec_nr["verdict"], "REFUSE")
        self.assertEqual(dec_nr["refusal"]["error"], "MISSING_REST_DISALLOWED")


class CalibrationDegradationAndProvenance(HardeningFixture):
    def test_cap_hits_and_nonfinite_multipliers_downgrade_passport_and_stay_json_valid(self):
        eng = copy.deepcopy(self.eng)
        c5 = eng.calibration[5]
        c5["caps"] = 1
        c5["health"]["conformal_cap_hits"] = 1
        c5["health"]["intervals_healthy"] = False
        c5["mult"][("personal", 0.90)] = c5["mult"][("personal", 0.90)].copy()
        c5["mult"][("personal", 0.90)][0] = float("nan")
        out = eng.predict(self.req)
        json.dumps(out, allow_nan=False)  # must never crash JSON serialization
        self.assertIsNone(out["queries"][0]["coordinates"][E.TARGETS[0]]["interval90"])
        self.assertEqual(out["passport"]["evidence_status"]["intervals"], "degraded_calibration")
        self.assertEqual(out["passport"]["evidence_status"]["session_ranking"], "degraded_calibration")
        self.assertFalse(out["reliability"]["available"])

    def test_cap_hit_with_finite_multipliers_suppresses_reliability_and_batch_selection(self):
        eng = copy.deepcopy(self.eng)
        c5 = eng.calibration[5]
        c5["caps"] = 1
        c5["health"]["conformal_cap_hits"] = 1
        c5["health"]["intervals_healthy"] = False
        c5["health"]["ranking_healthy"] = False
        c5["health"]["healthy"] = False
        out = eng.predict(self.req)
        self.assertFalse(out["reliability"]["available"])
        self.assertEqual(out["reliability"]["reason"], "degraded_calibration")
        self.assertIsNone(out["passport"]["outputs"]["reliability_score"])
        self.assertEqual(out["passport"]["evidence_status"]["intervals"], "degraded_calibration")
        self.assertEqual(out["passport"]["evidence_status"]["session_ranking"], "degraded_calibration")
        batch = G.EvidenceGateway(eng).select_batch([self.req], policy={"require_healthy_calibration": False})
        self.assertEqual(batch["scorable_requests"], 0)
        self.assertEqual(batch["selected_count"], 0)
        self.assertEqual(batch["items"][0]["batch_action"], "UNSCORABLE_EXCLUDED")

    def test_degenerate_calibration_scores_suppress_typical_flag(self):
        eng = copy.deepcopy(self.eng)
        eng.calibration[5]["calibration_scores"] = np.ones_like(eng.calibration[5]["calibration_scores"])
        out = eng.predict(self.req)
        self.assertFalse(out["reliability"]["available"])
        self.assertEqual(out["reliability"]["reason"], "degenerate_calibration_scores")
        self.assertEqual(out["passport"]["evidence_status"]["session_ranking"], "degraded_calibration")

    def test_caller_label_cannot_forge_provenance_origin(self):
        eng = copy.deepcopy(self.eng)
        eng.reference = "synthetic HABS H100 certified"
        out = eng.predict(self.req)
        inst = out["passport"]["instance"]
        self.assertEqual(inst["origin"], "caller_supplied")
        self.assertEqual(inst["status"], "fitted_by_caller")
        self.assertFalse(inst["trained_on_habs"])

        with threadpool_limits(limits=1):
            syn = E.Engine()
            syn.fit(self.train, instance_kind="synthetic_demonstration", reference_label="synthetic")
        syn.reference = "HABS H100 real participants"  # caller attempts to relabel synthetic engine
        out2 = syn.predict(self.req)
        self.assertEqual(out2["passport"]["instance"]["origin"], "synthetic_demonstration")
        self.assertEqual(out2["passport"]["instance"]["status"], "synthetic_demonstration_only")
        self.assertFalse(out2["passport"]["instance"]["trained_on_habs"])


class EvidenceGatewayContract(HardeningFixture):
    def test_verdicts_across_budgets_policies_and_actions(self):
        gw = G.EvidenceGateway(self.eng)
        # Budget 5, caller-fitted frozen engine: RETAIN when threshold is relaxed to 100%, FLAG_CAUTION when set very low.
        retain = gw.decide(self.req, {"max_calibration_percentile": 100.0})
        self.assertEqual(retain["schema"], G.DECISION_SCHEMA)
        self.assertEqual(retain["verdict"], "RETAIN")
        self.assertTrue(len(retain["applicable_evidence"]) >= 2)
        caution = gw.decide(self.req, {"max_calibration_percentile": 0.1})
        self.assertEqual(caution["verdict"], "FLAG_CAUTION")
        self.assertIn("reliability_score_above_caution_threshold", caution["reasons"])
        rejected = gw.decide(self.req, {"max_calibration_percentile": 0.1, "reject_caution": True})
        self.assertEqual(rejected["verdict"], "REFUSE")
        self.assertEqual(rejected["refusal"]["error"], "CAUTION_SESSION_REJECTED")

        # Budget 3 has unresolved personal interval gain on H100 -> EXPLORATORY by default, REFUSE if strict
        b3 = gw.decide(dict(self.req, budget=3))
        self.assertEqual(b3["verdict"], "EXPLORATORY")
        b3_strict = gw.decide(dict(self.req, budget=3), {"require_resolved_intervals": True})
        self.assertEqual(b3_strict["verdict"], "REFUSE")
        self.assertEqual(b3_strict["refusal"]["error"], "UNRESOLVED_INTERVAL_EVIDENCE")

        # Budget 0 has no flag -> EXPLORATORY by default, REFUSE if flag required
        b0 = gw.decide(dict(self.req, budget=0))
        self.assertEqual(b0["verdict"], "EXPLORATORY")
        b0_strict = gw.decide(dict(self.req, budget=0), {"require_flag_support": True})
        self.assertEqual(b0_strict["verdict"], "REFUSE")

        # Unsupported research actions refused with explicit evidence citation bound in applicable_evidence
        ga = gw.decide(self.req, {"action": "guided_acquisition"})
        self.assertEqual(ga["verdict"], "REFUSE")
        self.assertEqual(ga["refusal"]["error"], "UNSUPPORTED_RESEARCH_ACTION")
        self.assertIn("NEG-GUIDED-ACQUISITION", ga["refusal"]["details"]["evidence_ids"])
        self.assertIn("NEG-GUIDED-ACQUISITION", {e["id"] for e in ga["applicable_evidence"]})
        emo = gw.decide(self.req, {"action": "emotion_prediction"})
        self.assertEqual(emo["verdict"], "REFUSE")
        self.assertEqual(emo["refusal"]["error"], "OUT_OF_SCOPE_APPLICATION")

        # Overridden config refused under default policy, EXPLORATORY with zero bound evidence when relaxed,
        # and refusal provenance retains fit-time overrides even if engine.cfg is mutated back to frozen.
        with threadpool_limits(limits=1):
            alt = E.Engine(cfg={"seed": 777})
            alt.fit(self.train)
        gw_alt = G.EvidenceGateway(alt)
        self.assertEqual(gw_alt.decide(self.req)["verdict"], "REFUSE")
        exp = gw_alt.decide(self.req, {"require_frozen_config": False})
        self.assertEqual(exp["verdict"], "EXPLORATORY")
        self.assertEqual(exp["applicable_evidence"], [])
        alt.cfg["seed"] = E.config()["seed"]
        ref_mut = gw_alt.decide(dict(self.req, budget=4))
        self.assertEqual(ref_mut["verdict"], "REFUSE")
        self.assertFalse(ref_mut["provenance"]["config_matches_frozen"])
        self.assertIn("seed", ref_mut["provenance"]["config_overrides"])

    def test_synthetic_instance_never_retains_and_batch_selection_works(self):
        with threadpool_limits(limits=1):
            syn = E.Engine()
            syn.fit(self.train, instance_kind="synthetic_demonstration")
        gw_syn = G.EvidenceGateway(syn)
        out = gw_syn.decide(self.req, {"max_calibration_percentile": 100.0})
        self.assertEqual(out["verdict"], "EXPLORATORY")
        self.assertIn("synthetic_demonstration_instance", out["reasons"])
        self.assertEqual(gw_syn.decide(self.req, {"allow_synthetic": False})["verdict"], "REFUSE")

        reqs = [S.request_from(self.new, pid, 5) for pid in sorted(self.new.participant_id.unique())]
        reqs.append(dict(self.req, budget=4))  # invalid request in batch
        batch = G.EvidenceGateway(self.eng).select_batch(reqs, retention_rate=0.5)
        self.assertEqual(batch["scorable_requests"], 4)
        self.assertEqual(batch["selected_count"], 2)
        self.assertEqual(batch["items"][-1]["batch_action"], "REFUSED")

    def test_http_decide_endpoint(self):
        with threadpool_limits(limits=1):
            app = server.App(people=16)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            def post(path, payload):
                req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())

            st, body = post("/api/decide", {"request": app.demo["cases"][3]["request"]})
            self.assertEqual(st, 200)
            self.assertEqual(body["verdict"], "EXPLORATORY")  # synthetic demo instance
            st2, body2 = post("/api/decide", {"request": app.demo["cases"][3]["request"],
                                              "policy": {"allow_synthetic": False}})
            self.assertEqual(st2, 422)
            self.assertEqual(body2["verdict"], "REFUSE")
            st3, body3 = post("/api/decide", {"request": app.demo["cases"][3]["request"],
                                              "policy": {"action": "guided_acquisition"}})
            self.assertEqual(st3, 422)
            self.assertEqual(body3["refusal"]["error"], "UNSUPPORTED_RESEARCH_ACTION")
            # Malformed policy and non-dict JSON payloads return structured 422 REFUSE
            st4, body4 = post("/api/decide", {"request": app.demo["cases"][3]["request"], "policy": "not_a_dict"})
            self.assertEqual(st4, 422)
            self.assertEqual(body4["refusal"]["error"], "INVALID_POLICY")
            st5, body5 = post("/api/decide", [1, 2, 3])
            self.assertEqual(st5, 422)
            self.assertEqual(body5["refusal"]["error"], "INVALID_REQUEST")
            # Non-standard JSON constants (NaN / Infinity) are rejected as HTTP 400 INVALID_JSON
            raw_req = urllib.request.Request(base + "/api/decide", data=b'{"budget": NaN}',
                                             headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cm_nan:
                urllib.request.urlopen(raw_req)
            with cm_nan.exception as e_nan:
                self.assertEqual(e_nan.code, 400)
                self.assertEqual(json.loads(e_nan.read())["error"], "INVALID_JSON")
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()


class TargetLevelDecisions(HardeningFixture):
    """SINGULARITY S1: a session verdict cannot hide a target whose level the declared acquisition cannot identify."""

    def test_target_verdicts_follow_the_acquisition_contract(self):
        gw = G.EvidenceGateway(self.eng)
        relaxed = {"max_calibration_percentile": 100.0}
        base = gw.decide(self.req, relaxed)
        self.assertEqual(base["verdict"], "RETAIN")
        self.assertEqual(set(base["target_decisions"]), set(E.TARGETS))
        self.assertEqual({d["verdict"] for d in base["target_decisions"].values()}, {"RETAIN"})
        self.assertEqual(base["target_decisions"]["eda_rise"]["acquisition_status"], "assumes_stable_acquisition")
        unknown = gw.decide(dict(self.req, assurance={"acquisition": "unknown"}), relaxed)
        td = unknown["target_decisions"]
        self.assertEqual(unknown["verdict"], "RETAIN")  # the session verdict itself is unchanged
        self.assertEqual(td["rr_mad"]["verdict"], "RETAIN")
        self.assertEqual(td["heart_rate_change"]["verdict"], "RETAIN")
        self.assertEqual(td["eda_rise"]["verdict"], "EXPLORATORY")
        self.assertEqual(td["clean_0_1_relative"]["verdict"], "EXPLORATORY")
        self.assertIn("some_target_levels_not_identifiable_under_declared_acquisition", unknown["reasons"])
        strict = gw.decide(dict(self.req, assurance={"acquisition": "unknown"}),
                           relaxed | {"refuse_unidentifiable_targets": True})
        self.assertEqual(strict["target_decisions"]["eda_rise"]["verdict"], "REFUSE")
        self.assertEqual(strict["target_decisions"]["rr_mad"]["verdict"], "RETAIN")
        for q in strict["prediction"]["queries"]:  # refused coordinates are withheld, the others are served
            self.assertEqual(q["coordinates"]["eda_rise"], {"modality": "EDA", "withheld": "REFUSE"})
            self.assertIn("prediction", q["coordinates"]["rr_mad"])
        self.assertIn("acquisition_stability_assumed_not_declared", base["reasons"])
        # a changed interval rule is a construction check, not the H100-evaluated rule: session EXPLORATORY
        env = gw.decide(dict(self.req, assurance={"mode": "e13_maf", "acquisition": "declared_gain_range",
                                                  "gain_range": [0.5, 2]}), relaxed)
        self.assertEqual(env["verdict"], "EXPLORATORY")
        self.assertEqual(env["target_decisions"]["resp_log_amplitude"]["acquisition_status"], "envelope_applied")
        self.assertEqual(env["target_decisions"]["eda_rise"]["verdict"], "EXPLORATORY")
        # a stricter session verdict always dominates
        b3 = gw.decide(dict(self.req, budget=3))
        self.assertEqual({d["verdict"] for d in b3["target_decisions"].values()}, {"EXPLORATORY"})
        refused = gw.decide(self.req, {"max_calibration_percentile": 0.1, "reject_caution": True})
        self.assertEqual({d["verdict"] for d in refused["target_decisions"].values()}, {"REFUSE"})
