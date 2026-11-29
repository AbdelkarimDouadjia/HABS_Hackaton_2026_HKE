"""Engine tests on synthetic data only.  python -m unittest discover -s physiotrust/tests -t ."""
from __future__ import annotations

import copy
import io
import json
import os
import threading
import tokenize
import unittest
import unittest.mock
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from physiotrust import engine as E, reliability as rel, synthetic as S
from physiotrust.method import reliability_intervals as ri, session_models as sm
from physiotrust.tools import vendor_method

PKG = Path(E.__file__).resolve().parent
warnings.simplefilter("ignore")


class Fork(unittest.TestCase):
    def test_fork_is_exactly_the_generated_code(self):
        for name, text in vendor_method.generate().items():
            self.assertEqual(vendor_method._checked_out(PKG / "method" / name), text.encode("utf-8"), name)

    def test_no_eye_tokens_in_engine_code(self):
        # No executable name or string in the engine or fork refers to eye content. The only exceptions are the
        # rejection pattern itself (engine.py), the deliberately invalid demo input (server.py) and the synthetic
        # recording writer, whose eye channels exist so that tests can prove they are never read (synthetic_raw.py).
        # The raw-recording fork has its own token test (test_raw.py).
        content = __import__("re").compile(r"(?i)pupil|gaze")
        for p in sorted([*PKG.glob("*.py"), *PKG.glob("method/*.py")]):
            if p.name == "synthetic_raw.py":
                continue
            for tok in tokenize.generate_tokens(io.StringIO(p.read_text(encoding="utf-8")).readline):
                if tok.type in (tokenize.NAME, tokenize.STRING) and content.search(tok.string):
                    allowed = (p.name == "engine.py" and "pupil|gaze" in tok.string) or \
                              (p.name == "server.py" and tok.string == '"pupil_level"')
                    self.assertTrue(allowed, f"{p.name}: {tok.string[:60]}")

    def test_schema_equals_published_non_eye_definitions(self):
        from research.h100 import definitions as d
        from physiotrust.method import schema
        self.assertEqual(schema.E_COLS, d.E_COLS)
        self.assertEqual((schema.ECG_COLS, schema.G_COLS, schema.RESP_COLS), (d.ECG_COLS, d.G_COLS, d.RESP_COLS))
        self.assertEqual(len(E.TARGETS), 10)
        self.assertFalse(E.eye_columns([*schema.FEATURES, *schema.QUALITY, *E.TARGETS, *E.REST]))


class EngineFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with threadpool_limits(limits=1):
            cls.train = S.cohort(n_people=16, clips=24, seed=11)
            cls.eng = E.Engine()
            cls.report = cls.eng.fit(cls.train)
            cls.new = S.cohort(n_people=2, seed=12, id_prefix="new")
            cls.req = S.request_from(cls.new, "new000", 5)


class Assurance(EngineFixture):
    """SINGULARITY S1: versioned assurance contract; the E13 fallback is opt-in and matches the frozen campaign."""

    def _req(self, budget=5, drop=None, rest=True, **assurance):
        r = copy.deepcopy(self.req)
        r["budget"] = budget
        if drop:
            for clip in r["support"]:
                for t in drop:
                    clip["observed"][t] = None
        if not rest:
            r["rest"] = {}
        if assurance:
            r["assurance"] = assurance
        return r

    @staticmethod
    def _widths(out):
        return {t: [q["coordinates"][t]["interval90"][1] - q["coordinates"][t]["interval90"][0] for q in out["queries"]]
                for t in E.TARGETS}

    # predictions, intervals and ranking of the default path, computed at db83850 (before the assurance contract)
    GOLDEN_DB83850 = {"0": "70e7f7e280943120b2a806ee4618b0d54dc31b748f061178dea66a6654dce17f",
                      "1": "bc5fbb67d1afb5daf62c025cb68599984283133e3362b49aef52669db9e615b8",
                      "3": "7314d7ab2970df14909b746417f816ed1078978c2ff871d8d0dc4d4d6b59cb17",
                      "5": "7fa3dc07a1a9ef2643466666186d0bc4ae4141d3e5e26daabcf15b3d9c16e2ad",
                      "10": "1335ace9ba12af77d5f24c1df2edf067ebbbe1b4717053be7a24e29c01b0c115"}

    def test_default_numbers_equal_db83850(self):
        import hashlib
        with threadpool_limits(limits=1):
            for b, want in self.GOLDEN_DB83850.items():
                p = self.eng.predict(S.request_from(self.new, "new000", int(b)))
                got = hashlib.sha256(json.dumps([p["queries"], p["reliability"], p["interval_type"]],
                                                sort_keys=True).encode()).hexdigest()
                self.assertEqual(got, want, b)

    def test_default_is_the_frozen_rule(self):
        with threadpool_limits(limits=1):
            a = self.eng.predict(self._req())
            b = self.eng.predict(self._req(mode="frozen"))
        self.assertEqual(json.dumps(a["queries"]), json.dumps(b["queries"]))
        self.assertEqual(a["assurance"]["mode"], "frozen")
        self.assertFalse(a["assurance"]["fallback_applied"])
        self.assertEqual(set(a["assurance"]["interval_rule_by_target"].values()), {"personal_budget_5"})

    def test_halfwidths_match_campaign_e13(self):
        from physiotrust import campaign_e13 as C13
        rng = np.random.default_rng(3)
        cal5, cal0 = self.eng.calibration[5], self.eng.calibration[0]
        J = len(E.TARGETS)
        for trial in range(20):
            sup = {m: int(rng.integers(0, 2)) * int(rng.integers(1, 4)) for m in C13.MODALITIES}
            rest_spec = [t in E.rr.FULL_REST_SPECS for t in E.TARGETS]
            rest_ok = [bool(rng.integers(0, 2)) for _ in E.TARGETS]
            n5 = int(rng.integers(0, 6))
            rec = {"loo": {5: np.abs(rng.normal(size=(n5, J))), 0: np.zeros((0, J))},
                   "raw": {5: np.abs(rng.normal(size=(n5, J))), 0: np.zeros((0, J))},
                   "sup_obs": sup, "rest_spec": rest_spec, "rest_ok": rest_ok}
            for lv in E.rel.LEVELS:
                h, used = C13.halves(rec, {5: cal5, 0: cal0}, self.eng.population_mult, lv, self.eng.population.scale)
                s5 = E.rel.scales(rec["loo"][5], rec["raw"][5], cal5["tau"], cal5["tau_raw"])
                s0 = E.rel.scales(rec["loo"][0], rec["raw"][0], cal0["tau"], cal0["tau_raw"])
                ok = [(not sp) or ro for sp, ro in zip(rest_spec, rest_ok)]
                mine, mine_used = E.maf_halfwidths(cal5, cal0, self.eng.population_mult, s5, s0, sup, ok, lv)
                np.testing.assert_array_equal(mine, h["MAF"])
                np.testing.assert_array_equal(mine_used, used)

    def test_fallback_changes_only_unsupported_modalities(self):
        eda = [t for t in E.TARGETS if E.MODALITY[t] == "EDA"]
        with threadpool_limits(limits=1):
            frozen = self.eng.predict(self._req(drop=eda))
            maf = self.eng.predict(self._req(drop=eda, mode="e13_maf"))
        self.assertTrue(maf["assurance"]["fallback_applied"])
        for qf, qm in zip(frozen["queries"], maf["queries"]):
            for t in E.TARGETS:
                self.assertEqual(qf["coordinates"][t]["prediction"], qm["coordinates"][t]["prediction"])
        wf, wm = self._widths(frozen), self._widths(maf)
        rule = maf["assurance"]["interval_rule_by_target"]
        for t in E.TARGETS:
            if t in eda:
                self.assertIn(rule[t], ("personal_budget_0", "population"))
            else:
                self.assertEqual(rule[t], "personal_budget_5")
                np.testing.assert_allclose(wf[t], wm[t], rtol=0, atol=0)
        self.assertFalse(any("e13_maf" in w for w in maf["passport"]["unvalidated_conditions"]))
        self.assertEqual(maf["passport"]["evidence_status"]["intervals"], "construction_checked_e13")
        self.assertEqual(maf["passport"]["evidence_status"]["day1_intervals"], "construction_checked_e13")
        vocab = maf["passport"]["status_vocabulary"]
        self.assertTrue(all(v in vocab for v in maf["passport"]["evidence_status"].values() if isinstance(v, str)))
        self.assertEqual(frozen["passport"]["evidence_status"]["intervals"], "measured_eyefree_h100")
        self.assertTrue(any("e13_maf" in w for w in frozen["passport"]["unvalidated_conditions"]))
        # without rest, EDA falls back to population intervals (no rest feature for its prior)
        with threadpool_limits(limits=1):
            norest = self.eng.predict(self._req(drop=eda, rest=False, mode="e13_maf"))
        self.assertEqual({norest["assurance"]["interval_rule_by_target"][t] for t in eda}, {"population"})

    def test_mode_is_inert_at_budget_zero(self):
        with threadpool_limits(limits=1):
            a = self.eng.predict(self._req(budget=0))
            b = self.eng.predict(self._req(budget=0, mode="e13_maf"))
        self.assertEqual(json.dumps(a["queries"]), json.dumps(b["queries"]))
        self.assertFalse(b["assurance"]["fallback_applied"])
        self.assertTrue(any("needs personal intervals" in w for w in b["warnings"]))

    def test_declared_gain_range_widens_only_respiration_amplitude(self):
        with threadpool_limits(limits=1):
            base = self.eng.predict(self._req())
            env = self.eng.predict(self._req(acquisition="declared_gain_range", gain_range=[0.5, 2.0]))
            tested = self.eng.predict(self._req(mode="e13_maf", acquisition="declared_gain_range", gain_range=[0.5, 2.0]))
        self.assertEqual(env["assurance"]["target_applicability"][E.RESP_AMP]["status"], "envelope_untested_route")
        self.assertEqual(tested["assurance"]["target_applicability"][E.RESP_AMP]["status"], "envelope_applied")
        self.assertEqual(env["passport"]["evidence_status"]["intervals"], "construction_checked_e13")
        wb, we = self._widths(base), self._widths(env)
        for t in E.TARGETS:
            if t == E.RESP_AMP:
                np.testing.assert_allclose(np.subtract(we[t], wb[t]), 2 * np.log(2.0), rtol=0, atol=1e-9)
            else:
                np.testing.assert_allclose(we[t], wb[t], rtol=0, atol=0)
        app = env["assurance"]["target_applicability"]
        self.assertEqual(app["eda_rise"]["status"], "unsupported_no_known_gain_law")
        self.assertEqual(app["rr_mad"]["status"], "supported")
        # E14: EEG targets name the measured cause; non-EEG targets do not
        self.assertIn("quality gates", app["clean_0_1_relative"]["gain_mechanism"])
        self.assertNotIn("gain_mechanism", app["eda_rise"])
        self.assertIn("HABS-E14-EEG-GAIN-MECHANISM", env["passport"]["evidence_ids"])
        self.assertIn("HABS-E15-INDIVIDUAL-PERSISTENCE", env["passport"]["evidence_ids"])
        self.assertIn("HABS-E16-SPLIT-CONFORMAL", env["passport"]["evidence_ids"])
        self.assertIn("HABS-E17-INFORMATION-TIME", env["passport"]["evidence_ids"])  # budget 5
        self.assertIn("HABS-E18-INDIVIDUAL-REACTIVITY", env["passport"]["evidence_ids"])
        with threadpool_limits(limits=1):
            b3 = self.eng.predict(self._req(budget=3))
        self.assertNotIn("HABS-E17-INFORMATION-TIME", b3["passport"]["evidence_ids"])
        self.assertTrue(any("covered together only" in x and "not measured for this instance" in x
                            for x in env["passport"]["limitations"]))
        tweaked = E.Engine(dict(self.eng.cfg))
        tweaked.population, tweaked.calibration, tweaked.fit_report = self.eng.population, self.eng.calibration, self.eng.fit_report
        tweaked.population_mult, tweaked.population_caps = self.eng.population_mult, self.eng.population_caps
        tweaked._fit_cfg_overrides = {"seed": 1}  # a non-frozen configuration must not carry the HABS figure
        with threadpool_limits(limits=1):
            other = tweaked.predict(self._req())
        self.assertFalse(any("covered together only" in x for x in other["passport"]["limitations"]))

    def test_budget_zero_applicability_is_target_specific(self):
        with threadpool_limits(limits=1):
            out = self.eng.predict(self._req(budget=0, acquisition="unknown"))
            norest = self.eng.predict(self._req(budget=0, rest=False))
        app = out["assurance"]["target_applicability"]
        rest_targets = {E.TARGETS[j] for j in self.eng.population.rest_m}
        for t, a in app.items():
            self.assertNotEqual(a["information"], "calibration_support")
            self.assertEqual(a["information"] == "rest_prior", t in rest_targets and "rest_feature" in a)
            if a["gain_class"] == "invariant":
                self.assertEqual(a["status"], "supported")
            else:
                self.assertEqual(a["status"], "absolute_level_not_identifiable")
                self.assertIn("training population", a["gain_route"])
        self.assertEqual({a["information"] for a in norest["assurance"]["target_applicability"].values()},
                         {"population_only"})
        self.assertTrue(any("E13 measured" in w for w in norest["passport"]["unvalidated_conditions"]))

    def test_invalid_assurance_is_rejected(self):
        for bad in ({"mode": "magic"}, {"acquisition": "maybe"}, {"acquisition": "declared_gain_range"},
                    {"acquisition": "declared_gain_range", "gain_range": [1.2, 2]}, {"gain_range": [0.5, 2]},
                    {"extra": 1}, "frozen"):
            with self.assertRaises(E.EngineError) as ctx:
                self.eng.predict(dict(self.req, assurance=bad))
            self.assertEqual(ctx.exception.code, "INVALID_ASSURANCE", bad)


class Parity(EngineFixture):
    def test_population_and_records_equal_published_fit_m18(self):
        frame = pd.concat([self.train, S.cohort(n_people=3, seed=13, id_prefix="held")], ignore_index=True)
        test = frame.iloc[len(self.train):]  # one table with unique row labels, as in the published code
        cfg = E.config()
        stim = pd.Series(True, index=frame.index)
        with threadpool_limits(limits=1):
            residual, rest_m, rules = ri.fit_m18(self.train, test, stim, cfg, True)
            ref = ri.session_records(test, residual, rest_m, rules, stim, stim, True)
            mine = E.evaluation_records(self.eng.population, test)
        r2, _ = self.eng.population.residualize(test)
        np.testing.assert_array_equal(residual.to_numpy(), r2.to_numpy())
        self.assertEqual([r["pid"] for r in ref], [r["pid"] for r in mine])
        for a, b in zip(ref, mine):
            for k in ri.BUDGETS:
                np.testing.assert_array_equal(a["err"][k], b["err"][k])
            np.testing.assert_array_equal(a["loo"], b["loo"][5])
            np.testing.assert_array_equal(a["raw"], b["raw"][5])

    def test_budget5_calibration_equals_published(self):
        folds = sm.folds(self.train, 3, "reliability-cal", E.config()["seed"])
        stim = pd.Series(True, index=self.train.index)
        with threadpool_limits(limits=1):
            ref = sum(ri.run_folds(self.train, folds, stim, stim, E.config(), True).values(), [])
        tau, tau_raw, _ = ri.fold_priors(ref)
        mult, caps = ri.calibrate(ref, tau, tau_raw)
        c = self.eng.calibration[5]
        np.testing.assert_array_equal(tau, c["tau"])
        np.testing.assert_array_equal(tau_raw, c["tau_raw"])
        for key in [(a, lv) for a in rel.ARMS for lv in rel.LEVELS]:
            np.testing.assert_array_equal(mult[key], c["mult"][key])

    def test_request_path_equals_evaluation_path(self):
        # Same session through predict() (query targets withheld) and through evaluation_records (targets known).
        out = self.eng.predict(self.req)
        s = self.new[self.new.participant_id.eq("new000")]
        rec = E.evaluation_records(self.eng.population, s)[0]
        residual, base = self.eng.population.residualize(s)
        idx = list(rec["index"]).index(s.index[s.order.eq(out["queries"][0]["order"])][0])
        pos = list(s.index).index(rec["index"][idx])
        for j, t in enumerate(E.TARGETS):
            truth = s[t].iloc[pos]
            pred = out["queries"][0]["coordinates"][t]["prediction"]
            if np.isfinite(truth) and pred is not None:
                err = abs(truth - pred) / self.eng.population.scale[j]
                self.assertAlmostEqual(err, rec["err"][5][idx, j], places=9)


class Behaviour(EngineFixture):
    def test_fit_report(self):
        self.assertEqual(self.report["training_participants"], 16)
        self.assertTrue(all(v == 0 for v in self.report["conformal_cap_hits"].values()))

    def test_prediction_shape_and_intervals(self):
        out = self.eng.predict(self.req)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["interval_type"], E.capabilities()["budgets"]["5"]["intervals"])
        for q in out["queries"]:
            self.assertEqual(set(q["coordinates"]), set(E.TARGETS))
            for c in q["coordinates"].values():
                if c["prediction"] is not None and "interval90" in c:
                    lo8, hi8 = c["interval80"]
                    lo9, hi9 = c["interval90"]
                    self.assertTrue(lo9 <= lo8 <= c["prediction"] <= hi8 <= hi9)
        self.assertEqual(json.dumps(out, allow_nan=False), json.dumps(self.eng.predict(self.req), allow_nan=False))

    def test_every_budget_runs_and_respects_capabilities(self):
        for b in rel.BUDGETS:
            out = self.eng.predict(dict(self.req, budget=b))
            cap = E.capabilities()["budgets"][str(b)]
            has = "interval90" in next(iter(out["queries"][0]["coordinates"].values()))
            self.assertEqual(has, cap["intervals"] in ("personal", "global"), b)
            self.assertEqual(out["reliability"]["available"], cap["flag"], b)
        zero = self.eng.predict(dict(self.req, budget=0))
        self.assertEqual(zero["budget"]["usable_support_clips"], 0)

    def test_passport_statuses_follow_the_evidence_not_the_code(self):
        vocab = set(E.EVIDENCE_STATUS)
        for b in rel.BUDGETS:
            out = self.eng.predict(dict(self.req, budget=b))
            p, cap = out["passport"], E.capabilities()["budgets"][str(b)]
            self.assertEqual(p["schema"], "physiotrust.passport/1")
            self.assertTrue(set(p["evidence_status"].values()) <= vocab, b)
            st = p["evidence_status"]
            # statuses come from this budget's own eye-free H100 rules (E3-E5), never from another budget or protocol
            h = cap["h100_eyefree"]
            self.assertNotIn("historical_pipeline_h100", st.values())
            self.assertNotIn("measured_research_protocol", st.values())
            expect = {"measured": "measured_eyefree_h100", "not_resolved": "not_resolved_eyefree_h100"}
            self.assertEqual(st["intervals"], expect[h["intervals"]], b)
            self.assertEqual(st["intervals"] == "not_resolved_eyefree_h100", b == 3)  # P failed at budget 3 on H100
            if cap["flag"]:
                self.assertEqual(st["session_ranking"], expect[h["ranking_and_flag"]])
                self.assertEqual(st["caution_threshold_75th_percentile"], st["session_ranking"])
            else:
                self.assertEqual((st["session_ranking"], st["caution_threshold_75th_percentile"]), ("unsupported",) * 2)
            # E5 judged budgets 0 and 5 only (two cohorts, shared stimuli)
            self.assertEqual(st["new_cohort"], "evaluated_limited_eyefree_h100" if b in (0, 5) else "not_evaluated")
            if cap["flag"]:
                self.assertTrue(any("not under cohort shift" in w for w in p["unvalidated_conditions"]))
            self.assertEqual(st["additional_calibration_targeting"], "unsupported")
            self.assertEqual(st["eye_free_raw_extraction"], "measured_eyefree_h100")
            # Day-1 statuses come from E6a's own frozen rules at this budget; E8 marks earlier-visit calibration
            d1 = cap["day1_eyefree"]
            habs = {"measured": "measured_eyefree_habs", "not_resolved": "not_resolved_eyefree_habs"}
            self.assertEqual(st["day1_intervals"], habs[d1["intervals"]], b)
            self.assertEqual(st.get("day1_session_ranking"),
                             None if d1["ranking_and_flag"] is None else habs[d1["ranking_and_flag"]], b)
            # pinned from the scored E6a decision: P failed at budgets 0 and 1 on Day 1
            self.assertEqual(st["day1_intervals"] == "not_resolved_eyefree_habs", b == 1, b)
            self.assertEqual(st["earlier_visit_calibration"], "not_supported_eyefree_habs")
            warned = any("cohort(s) 5" in w for w in p["unvalidated_conditions"])
            self.assertEqual(warned, b in (0, 5), b)
            # E10: the respiration-belt blind spot at positive budgets; E13: acquisition exposure at every budget
            self.assertEqual(any("respiration-belt" in w for w in p["unvalidated_conditions"]), b > 0, b)
            self.assertIn("HABS-E10-DEGRADATION", p["evidence_ids"])
            self.assertIn("HABS-E13-IDENTIFIABILITY", p["evidence_ids"])
            self.assertTrue(any("E13 measured" in w for w in p["unvalidated_conditions"]), b)
            self.assertEqual(set(p["target_applicability"]), set(E.TARGETS))
            self.assertTrue({"H100-EYEFREE-E3", "H100-EYEFREE-E4"} <= set(p["evidence_ids"]))
            self.assertEqual(p["inputs"]["usable_support_clips"], out["budget"]["usable_support_clips"])
            self.assertEqual(p["inputs"]["eye_data"], "rejected")
            self.assertEqual(p["instance"]["status"], "fitted_by_caller")
            self.assertIn("not a probability", p["outputs"]["interval_meaning"])
            self.assertEqual(p["unvalidated_conditions"][:len(out["warnings"])], out["warnings"])
            text = json.dumps(p).lower()
            for word in ("guarantee of correctness", "probability of being correct", "confidence: "):
                self.assertNotIn(word, text)

    def test_missing_modality_support_is_flagged_from_e10(self):
        frozen = E.parse_assurance({})
        app = lambda bm, k, a=frozen: E.target_applicability(k, bm, [], self.eng.population.rest_m, a)
        bm = {"ECG": 3, "EDA": 0, "EEG": 5, "Respiration": 5}
        w = E._degradation_warnings(bm, 5, app(bm, 5))
        self.assertTrue(any("no usable support for EDA" in x for x in w))
        self.assertFalse(any("no usable support for ECG" in x for x in w))
        # budget 0: no E10 lines, but the E13 acquisition line stays (prediction anchored on the population's scale)
        zero = E._degradation_warnings({"EDA": 0}, 0, app({"EDA": 0}, 0))
        self.assertFalse(any("no usable support" in x or "respiration-belt" in x or "e13_maf" in x for x in zero))
        self.assertTrue(any("E13 measured" in x for x in zero))
        # E13: the gain-exposed targets are named, invariant ones are not; the opt-in fallback is offered
        gain = next(x for x in w if "E13 measured" in x)
        named, invariant = gain.split("): ", 1)[1].split("; gain-invariant on these recordings: ")
        self.assertIn("eda_rise", named)
        self.assertIn("resp_log_amplitude", named)
        self.assertNotIn("rr_mad", named)
        self.assertIn("rr_mad", invariant.split(";")[0])
        self.assertTrue(any("e13_maf" in x for x in w))
        self.assertFalse(any("e13_maf" in x for x in E._degradation_warnings(bm, 5, app(bm, 5), fallback_applied=True)))
        # a declared stable acquisition closes the E13 line
        stable = E.parse_assurance({"assurance": {"acquisition": "stable"}})
        self.assertFalse(any("E13 measured" in x for x in E._degradation_warnings(bm, 5, app(bm, 5, stable))))
        # the E13 block stands on its own when a matrix carries no E10 degradation block
        only_e13 = {k: v for k, v in E.capabilities().items() if k != "degradation"}
        with unittest.mock.patch.object(E, "capabilities", return_value=only_e13):
            alone = E._degradation_warnings(bm, 5, app(bm, 5))
        self.assertTrue(any("E13 measured" in x for x in alone))
        self.assertFalse(any("no usable support" in x or "E10" in x for x in alone))
        full = {"ECG": 3, "EDA": 2, "EEG": 5, "Respiration": 5}
        self.assertFalse(any("e13_maf" in x for x in E._degradation_warnings(full, 5, app(full, 5))))

    def test_missing_rest_and_missing_slots_are_warnings(self):
        self.assertTrue(any("resting" in w for w in self.eng.predict(dict(self.req, rest={}))["warnings"]))
        late = dict(self.req, support=[s for s in self.req["support"] if s["order"] > 5])
        self.assertTrue(any("no support clip" in w for w in self.eng.predict(late)["warnings"]))

    def test_unknown_cohort_and_malformed_nesting(self):
        self.refuse(dict(self.req, cohort="elsewhere"), "UNKNOWN_COHORT")
        q = copy.deepcopy(self.req)
        q["support"][0]["observed"] = [1, 2]
        self.refuse(q, "INVALID_CLIP")
        self.refuse(dict(self.req, rest=[1]), "INVALID_REQUEST")
        q = copy.deepcopy(self.req)
        q["queries"][0]["video"] = "video_never_seen"
        self.assertTrue(any("never seen" in w for w in self.eng.predict(q)["warnings"]))

    def test_request_intervals_equal_calibrated_half_widths(self):
        # The served half-width equals multiplier x scale x population scale at every budget that returns intervals.
        s = self.new[self.new.participant_id.eq("new000")]
        rec = E.evaluation_records(self.eng.population, s)[0]
        for b in rel.BUDGETS:
            cap = E.capabilities()["budgets"][str(b)]
            if cap["intervals"] not in ("personal", "global"):
                continue
            out = self.eng.predict(dict(self.req, budget=b))
            c = self.eng.calibration[b]
            sig = rel.scales(rec["loo"][b], rec["raw"][b], c["tau"], c["tau_raw"])[cap["intervals"]]
            for j, t in enumerate(E.TARGETS):
                item = out["queries"][0]["coordinates"][t]
                if item["prediction"] is None:
                    continue
                half = (item["interval90"][1] - item["interval90"][0]) / 2
                self.assertAlmostEqual(half, c["mult"][(cap["intervals"], .90)][j] * sig[j] * self.eng.population.scale[j], 9)
            if cap["flag"]:
                self.assertAlmostEqual(out["reliability"]["score"], rel.score(c["mult"], rel.scales(
                    rec["loo"][b], rec["raw"][b], c["tau"], c["tau_raw"])), 9)

    def refuse(self, req, code):
        with self.assertRaises(E.EngineError) as cm:
            self.eng.predict(req)
        self.assertEqual(cm.exception.code, code)

    def test_refusals(self):
        r = copy.deepcopy(self.req)
        self.refuse(dict(r, budget=4), "UNSUPPORTED_BUDGET")
        self.refuse(dict(r, budget="5"), "UNSUPPORTED_BUDGET")
        self.refuse(dict(r, participant_id="example-id"), "IDENTIFIER_REJECTED")
        self.refuse(dict(r, rest={"pupil_level": 1.0}), "EYE_DATA_REJECTED")
        self.refuse(dict(r, rest={"rest_unknown": 1.0}), "UNKNOWN_REST_FEATURES")
        self.refuse(dict(r, day=1), "UNSUPPORTED_CONFIGURATION")
        self.refuse(dict(r, queries=[]), "NO_QUERIES")
        q = copy.deepcopy(r)
        q["queries"][0]["observed"] = {"rr_mad": 1.0}
        self.refuse(q, "QUERY_TARGETS_GIVEN")
        q = copy.deepcopy(r)
        q["queries"] = [{k: v for k, v in q["support"][-1].items() if k != "observed"}]
        q["support"] = q["support"][:-1]
        self.refuse(q, "QUERY_OUTSIDE_VALIDATED_RANGE")
        q = copy.deepcopy(r)
        q["support"][1]["start_s"] = q["support"][0]["start_s"] + 1
        self.refuse(q, "INVALID_CHRONOLOGY")
        q = copy.deepcopy(r)
        q["support"][0]["observed"]["pupil_late_change"] = 0.1
        self.refuse(q, "EYE_DATA_REJECTED")
        q = copy.deepcopy(r)
        q["support"][0]["observed"]["rr_mad"] = float("nan")
        self.refuse(q, "INVALID_TARGET_VALUE")
        q = copy.deepcopy(r)
        q["queries"][0]["video"] = q["support"][0]["video"]
        self.refuse(q, "QUERY_VIDEO_IN_SUPPORT")

    def test_training_validation(self):
        with self.assertRaises(E.EngineError) as cm:
            E.Engine().fit(self.train.assign(pupil_level=1.0))
        self.assertEqual(cm.exception.code, "EYE_DATA_REJECTED")
        with self.assertRaises(E.EngineError) as cm:
            E.Engine().fit(self.train[self.train.participant_id.isin(self.train.participant_id.unique()[:5])])
        self.assertEqual(cm.exception.code, "INSUFFICIENT_TRAINING")
        with self.assertRaises(E.EngineError) as cm:
            E.Engine().fit(self.train.drop(columns=["rr_mad"]))
        self.assertEqual(cm.exception.code, "MISSING_COLUMNS")
        with self.assertRaises(E.EngineError) as cm:
            E.Engine().predict(self.req)
        self.assertEqual(cm.exception.code, "NOT_FITTED")

    def test_held_person_must_be_new(self):
        with self.assertRaises(E.EngineError) as cm:
            self.eng.population.residualize(self.train.head(3))
        self.assertEqual(cm.exception.code, "ID_LEAKAGE")


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        from physiotrust import server
        with threadpool_limits(limits=1):
            cls.app = server.App(people=16)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.app))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def call(self, path, body=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_endpoints(self):
        for path in ("/api/health", "/api/capabilities", "/api/evidence", "/api/demo"):
            status, body = self.call(path)
            self.assertEqual(status, 200, path)
            json.loads(body)
        status, body = self.call("/")
        self.assertEqual(status, 200)
        self.assertIn(b"PhysioTrust", body)
        self.assertEqual(self.call("/api/nothing")[0], 404)

    def test_demo_cases_run_and_failures_refuse(self):
        demo = json.loads(self.call("/api/demo")[1])
        for case in demo["cases"]:
            status, body = self.call("/api/predict", case["request"])
            self.assertEqual(status, 200, case["id"])
            self.assertEqual(json.loads(body)["passport"]["instance"]["status"], "synthetic_demonstration_only")
        self.assertEqual({c["id"].split("-b")[1] for c in demo["cases"]}, {"0", "1", "3", "5", "10"})
        codes = []
        for case in demo["failures"]:
            status, body = self.call("/api/predict", case["request"])
            out = json.loads(body)
            codes.append(out.get("error", "accepted"))
            self.assertIn(status, (200, 422))
        self.assertEqual(codes, ["EYE_DATA_REJECTED", "IDENTIFIER_REJECTED", "UNSUPPORTED_BUDGET",
                                 "QUERY_OUTSIDE_VALIDATED_RANGE", "QUERY_TARGETS_GIVEN", "INVALID_CHRONOLOGY",
                                 "UNKNOWN_TARGETS", "accepted", "accepted"])
        self.assertEqual(self.call("/api/predict", b"{not json")[0], 400)

    def test_decision_lab_and_modality_check_are_served_from_measured_evidence(self):
        ev = json.loads(self.call("/api/evidence")[1])
        ids = {c["id"]: c for c in ev["claims"]}
        sel = ids["REL-H100-B5"]["selective"]
        self.assertLess(sel["r50"]["personal"], sel["r50"]["full"])
        self.assertEqual(len(sel["keep_reliable_half_gain"]["id_ci95"]), 2)
        self.assertIn("guided_share_of_oracle_at_half", ids["REL-H100-B5"]["acquisition"])
        if "REL-C2-MODALITY" in ids:
            readings = {v["reading"] for v in ids["REL-C2-MODALITY"]["interval_gain_by_modality"].values()}
            self.assertTrue(readings <= {"shown", "shown worse", "not resolved", "undefined"})
        page = self.call("/")[1]
        for marker in (b'id="decide"', b"Research decision lab", b"Nothing in between is interpolated", b'id="modview"'):
            self.assertIn(marker, page)

    def test_served_evidence_matches_file(self):
        self.assertEqual(json.loads(self.call("/api/evidence")[1]),
                         json.loads((PKG / "evidence.json").read_text(encoding="utf-8")))


class EvidenceSources(unittest.TestCase):
    WS = Path(os.environ.get("PHYSIOTRUST_WORKSPACE", "."))  # the receipts live in the team's local workspace only

    def test_evidence_regenerates_from_receipts(self):
        from physiotrust.tools import build_evidence
        if not (self.WS / build_evidence.SOURCES).exists():
            self.skipTest("receipts not available on this machine")
        built = json.dumps(build_evidence.build(self.WS), indent=1, allow_nan=False) + "\n"
        self.assertEqual(built, (PKG / "evidence.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
