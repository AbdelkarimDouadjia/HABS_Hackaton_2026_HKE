"""E31C: slot intervention, score identity, training solver, labels, fixture run, strict scorer (FREEZE_E31C.md)."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from physiotrust import campaign_e31c as C31
from physiotrust import e30c_reference as R30
from physiotrust import e31c_ambiguity as A
from physiotrust import reference_stability as RS
from physiotrust.synthetic_raw import write_release
from physiotrust.verify import score_e31c as S31


class SlotIntervention(unittest.TestCase):
    def test_slot_spike_hits_one_physical_clip_and_keeps_missingness(self):
        V = np.array([[0.0, np.nan], [0.0, 0.0], [0.0, 0.0]])      # A on clip 1; B missing on clip 1
        W = A.perturb(V, "SLOT_SPIKE_POS")
        np.testing.assert_array_equal(np.isnan(W), np.isnan(V))
        self.assertEqual([(int(i), int(j)) for i, j in zip(*np.nonzero(np.nan_to_num(W - V)))], [(0, 0)])
        acc = A.slot_accounting(V)
        self.assertEqual((acc["valid_clips"], acc["affected_coordinates"],
                          acc["unavailable_on_slot_but_observed_elsewhere"]), (3, 1, 1))
        Wc = A.perturb(V, "COORD_SPIKE_POS")                        # E30C's per-coordinate spike: two clips
        self.assertEqual(sorted({int(i) for i, _ in zip(*np.nonzero(np.nan_to_num(Wc - V)))}), [0, 1])

    def test_slot_skips_empty_rows_and_empty_support(self):
        V = np.array([[np.nan, np.nan], [1.0, np.nan]])
        self.assertEqual(A.slot_row(V), 1)
        self.assertIsNone(A.slot_row(np.full((2, 2), np.nan)))
        self.assertEqual(A.slot_accounting(np.full((0, 3), np.nan))["slot_perturbed"], 0)

    def test_other_conditions_delegate_to_e30c(self):
        V = np.array([[0.2, np.nan], [0.5, 1.0]])
        for k in ("CLEAN", "SHIFT_POS", "SHIFT_NEG", "SCALE3"):
            np.testing.assert_array_equal(A.perturb(V, k), R30.perturb(V, k))
        with self.assertRaises(ValueError):
            A.perturb(V, "SPIKE_POS")


class ScoreAndEstimates(unittest.TestCase):
    def test_term_weights_reproduce_e30c_session_score(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            B = rng.normal(size=(int(rng.integers(1, 12)), A.J))
            B[rng.random(B.shape) < 0.3] = np.nan
            theta = rng.normal(size=A.J)
            want = R30._session_scores(B, theta)[0]
            got = A.session_score(B, theta, A.term_weights(B, np.ones(A.J, bool)))
            if np.isnan(want):
                self.assertTrue(np.isnan(got))
            else:
                self.assertAlmostEqual(got, want, places=12)

    def test_base_estimates(self):
        rules = [("normal", 5.0), ("laplace", 2.0), ("zero", 1.0)] + [("huber", 3.0)] * (A.J - 3)
        V = np.array([[0.1] * A.J, [2.5] * A.J, [0.3] * A.J, [np.nan] * A.J])
        pr = np.linspace(-0.2, 0.2, A.J)
        th = A.base_estimates(V, pr, rules)
        for j in range(A.J):
            v = V[:, j][np.isfinite(V[:, j])]
            self.assertEqual(th[0, j], pr[j])
            self.assertAlmostEqual(th[1, j], RS.estimate(v, prior=pr[j], lam=rules[j][1], kind=rules[j][0]), places=12)
            self.assertAlmostEqual(th[2, j], RS.estimate(np.array([0.1, 0.3]), prior=pr[j], lam=rules[j][1],
                                                         kind=rules[j][0]), places=12)


def _toy_training(seed=1, sessions=25, shift=0.3):
    rng = np.random.default_rng(seed)
    ts = A.TrainingSet()
    rules = [("normal", 5.0)] * A.J
    for _ in range(sessions):
        lvl = rng.normal(shift, 0.6, A.J)
        V = lvl + rng.normal(0, 0.7, (5, A.J))
        V[rng.random(V.shape) < 0.15] = np.nan
        B = lvl + rng.normal(0, 0.8, (12, A.J))
        ts.add_session(V, np.zeros(A.J), rules, B)
    return ts


class TrainingSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts = _toy_training()
        cls.fw = A.fit_fold_weights(cls.ts)

    def _objective(self, w):
        ref = {e: min(A.risk(self.ts, e, a) for a in A._a0_weights()) for e in A.FAMILY}
        return max(A.risk(self.ts, e, w) - ref[e] for e in A.FAMILY)

    def test_simplex_and_structure(self):
        for k in ("SHRINK_T", "MIX_T", "CLEAN_FIT"):
            w = self.fw[k]
            self.assertTrue(np.all(w >= 0))
            self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertEqual(self.fw["SHRINK_T"][2], 0.0)
        self.assertIn(self.fw["selected_arm"], A.A0)

    def test_clean_cap_and_nesting(self):
        cap = self.fw["training_clean_cap"]
        for k in ("SHRINK_T", "MIX_T"):
            self.assertLessEqual(A.risk(self.ts, "CLEAN", self.fw[k]), cap + 1e-12)
        self.assertLessEqual(self._objective(self.fw["MIX_T"]), self._objective(self.fw["SHRINK_T"]) + 1e-12)

    def test_grid_solution_matches_brute_force(self):
        cap = self.fw["training_clean_cap"]
        G = A.simplex_grid(0.005)
        best = min((self._objective(w), tuple(w)) for w in G if A.risk(self.ts, "CLEAN", w) <= cap + 1e-12)
        self.assertLessEqual(self._objective(self.fw["MIX_T"]), best[0] + 2e-4)

    def test_clean_fit_minimises_clean_risk(self):
        r = A.risk(self.ts, "CLEAN", self.fw["CLEAN_FIT"])
        for w in A.simplex_grid(0.05):
            self.assertLessEqual(r, A.risk(self.ts, "CLEAN", w) + 1e-4)

    def test_weights_deterministic_and_training_sensitive(self):
        """Replaces a vacuous test (acceptance C3). Weights are a deterministic function of the training set, and a
        different training set can move them (so equality under held-data changes is not trivially true). The
        full-pipeline held/training separation witness (fold 0: held targets changed -> fold weights, cap, selected
        arm and training max regret identical; training targets changed -> all weights moved) is recorded in
        research/arena/challenger_a/dominion/ACCEPTANCE_E31C.md; it takes about 8 minutes per pipeline run."""
        again = A.fit_fold_weights(_toy_training())
        for k in ("SHRINK_T", "MIX_T", "CLEAN_FIT"):
            np.testing.assert_array_equal(again[k], self.fw[k])
        other = A.fit_fold_weights(_toy_training(seed=7, shift=2.0))
        self.assertTrue(any(not np.array_equal(other[k], self.fw[k]) for k in ("SHRINK_T", "MIX_T", "CLEAN_FIT")))

    def test_session_records_fits_on_training_rows_only(self):
        """Source-level guard: the only fit call in session_records receives the rows outside the held fold."""
        src = inspect.getsource(A.session_records)
        self.assertIn("train, held = frame[outer != f], frame[outer == f]", src)
        self.assertEqual(src.count("fit_fold_weights("), 1)
        self.assertIn("fit_fold_weights(training_set(train, cfg))", src)


def _analysis(mr_shrink=0.03, mr_mix=0.02, lo=0.002, hi=0.015, clean_up=0.003, trim=0.2):
    """A minimal analysis dict for label tests (labels only read contrasts, max_regret, worst_condition, folds)."""
    c = lambda m, l, h, u=None: {"mean": m, "ci95": [l, h], "upper95_one_sided": h if u is None else u}  # noqa: E731
    folds = {str(f): {"weights": {"SHRINK_T": {"POP": .4, "PERSONAL": .6, "TRIM1": 0.0},
                                  "MIX_T": {"POP": .4, "PERSONAL": .6 - trim, "TRIM1": trim},
                                  "CLEAN_FIT": {"POP": 0.0, "PERSONAL": 1.0, "TRIM1": 0.0}}} for f in range(4)}
    return {"insufficient_sessions": False, "max_regret": {"SHRINK_T": mr_shrink, "MIX_T": mr_mix},
            "worst_condition": {"SHRINK_T": "SHIFT"},
            "contrasts": {"MAXREGRET_SHRINK_T_minus_MIX_T": c(mr_shrink - mr_mix, lo, hi),
                          "MAXREGRET_PERSONAL_minus_SHRINK_T": c(0.1, 0.05, 0.15),
                          "MAXREGRET_CLEAN_FIT_minus_MIX_T": c(0.05, 0.01, 0.09),
                          "CLEAN_MIX_T_minus_PERSONAL": c(0.002, 0.0, 0.004, clean_up),
                          "CLEAN_SHRINK_T_minus_PERSONAL": c(0.002, 0.0, 0.004),
                          "CLEAN_FIXED_SHRINK_minus_PERSONAL": c(0.004, 0.001, 0.007, 0.0065)},
            "meta": {"folds": folds}}


def _leviathan_cases(a):
    """(name, mutation, expected problem) for receipts that satisfy every /2 identity but are logically impossible."""
    J, K = A.J, A.K

    def slot(**kw):
        return lambda r: a(r)["slot_accounting"].update(kw)

    def one_slot(r, **kw):
        n = a(r)["sessions"]
        a(r)["slot_accounting"].update(physically_perturbed_slots=1, unavailable_on_slot_but_observed_elsewhere=0,
                                       slot_row_counts={"-1": n - 1, "0": 1, "1": 0, "2": 0, "3": 0, "4": 0}, **kw)

    def rename(keys):
        def m(r):
            f = a(r)["meta"]["folds"]
            a(r)["meta"]["folds"] = dict(zip(keys, f.values()))
        return m

    def fold0(key, val):
        return lambda r: a(r)["meta"]["folds"]["0"].__setitem__(key, val)

    def empty_fold(r):
        f = a(r)["meta"]["folds"]
        f["1"]["held_sessions"] += f["0"]["held_sessions"]
        f["0"]["held_sessions"] = 0

    def worst_mod(r):
        wm, mm = a(r)["worst_modality"]["CLEAN"], a(r)["mae_modality"]["CLEAN"]["PERSONAL"]
        wm["PERSONAL"] = next(m for m in mm if m != wm["PERSONAL"])

    return [
        ("affected > J x perturbed", lambda r: one_slot(r, valid_clips=K, affected_coordinate_sessions=J * 40,
                                                         coordinate_sessions_with_support=J * 40),
         "slot_accounting_inconsistent"),
        ("valid clips > K x perturbed", lambda r: one_slot(r, valid_clips=K * a(r)["sessions"],
                                                            affected_coordinate_sessions=J,
                                                            coordinate_sessions_with_support=J),
         "slot_accounting_inconsistent"),
        ("support > J x sessions", lambda r: slot(affected_coordinate_sessions=J * a(r)["sessions"] + 7,
                                                  coordinate_sessions_with_support=J * a(r)["sessions"] + 7)(r),
         "slot_accounting_inconsistent"),
        ("arbitrary fold keys", rename(["a", "b", "c", "d"]), "folds_not_four"),
        ("fold keys 1..4", rename(["1", "2", "3", "4"]), "folds_not_four"),
        ("empty fold", empty_fold, "fold_held_sessions_do_not_sum"),
        ("training sessions Boolean", fold0("training_sessions", True), "fold_training_sessions_invalid"),
        ("training clean cap Boolean", fold0("training_clean_cap", True), "fold_training_numbers_invalid"),
        ("training nesting violated", lambda r: a(r)["meta"]["folds"]["0"]["training_max_regret"].__setitem__(
            "MIX_T", 0.9), "training_nesting_violated"),
        ("queries below sessions", lambda r: a(r).__setitem__("queries", 1), "queries_invalid"),
        ("query key malformed", lambda r: a(r)["meta"].__setitem__("query_key_sha256", "x"),
         "query_key_digest_malformed"),
        ("oracle below max regret", lambda r: a(r)["participant_oracle_regret"].__setitem__(
            "PERSONAL", a(r)["max_regret"]["PERSONAL"] - 0.01), "oracle_regret_below_max_regret"),
        ("degradation", lambda r: a(r)["degradation"]["SHIFT"].__setitem__(
            "PERSONAL", a(r)["degradation"]["SHIFT"]["PERSONAL"] + 0.05), "degradation_not_rederived"),
        ("worst modality", worst_mod, "worst_modality_not_rederived"),
    ]


def _v3_cases(a):
    """score_e31c/4: reproducers of the independent re-acceptance of /3 (V3-01..V3-07, V3-09)."""
    K = A.K

    def dec(key, val):
        return lambda r: r["E31C"]["decisions"]["predictions"].__setitem__(key, val)

    def first_pred(r):
        k = next(iter(r["E31C"]["decisions"]["predictions"]))
        v = r["E31C"]["decisions"]["predictions"][k]
        r["E31C"]["decisions"]["predictions"][k] = int(v)

    def insufficient(extra=None, meta=None):
        def m(r):
            an = a(r)
            new = {"status": "computed", "insufficient_sessions": True, "sessions": 29, "frozen": an["frozen"],
                   "meta": an["meta"] if meta is None else meta}
            if extra:
                new.update({k: an[k] for k in extra})
            r["E31C"]["analysis"] = new
            r["E31C"]["decisions"] = A.labels(new)
        return m

    def big_mae(r):
        a(r)["mae_equal_modality"]["CLEAN"]["POP"] = 10 ** 400

    def off_grid(r):
        w = a(r)["meta"]["folds"]["0"]["weights"]["MIX_T"]
        w["TRIM1"] = round(w["TRIM1"] + 2e-9, 12)
        w["POP"] = w["POP"] - 2e-9 if w["POP"] > 1e-8 else w["POP"]
        w["PERSONAL"] = 1.0 - w["POP"] - w["TRIM1"]

    def rows_at_last(r):
        n = a(r)["sessions"]
        a(r)["slot_accounting"]["slot_row_counts"] = {"-1": n - a(r)["slot_accounting"]["physically_perturbed_slots"],
                                                      **{str(k): 0 for k in range(K - 1)},
                                                      str(K - 1): a(r)["slot_accounting"]["physically_perturbed_slots"]}

    return [
        ("V3-01 insufficient path keeps the full analysis", insufficient(extra=("mae_equal_modality",)),
         "insufficient_analysis_keys_not_exact"),
        ("V3-01 insufficient path with garbage parity", insufficient(meta={"personal_parity_max_abs": 7.0}),
         "personal_parity_invalid"),
        ("V3-01 insufficient folds do not sum to sessions", insufficient(), "insufficient_folds_inconsistent"),
        ("V3-02 frozen shift Boolean", lambda r: a(r)["frozen"].__setitem__("shift", True), "frozen_constants_differ"),
        ("V3-02 frozen K float", lambda r: a(r)["frozen"].__setitem__("K", 5.0), "frozen_constants_differ"),
        ("V3-03 prediction stored as integer", first_pred, "stored_predictions_differs_from_rederived"),
        ("V3-04 400-digit MAE", big_mae, "mae_not_finite_nonnegative"),
        ("V3-05 completeness flag without counts", lambda r: r["extraction"]["counts"].__setitem__(
            "timed_out_recordings", 3), "extraction_completeness_not_rederived"),
        ("V3-05 unresolved manifest", lambda r: r["extraction"].__setitem__(
            "unresolved_recording_manifest_sha256", "0" * 64), "extraction_completeness_not_rederived"),
        ("V3-05 zero recordings planned", lambda r: (r["extraction"].__setitem__("recordings_planned", 0),
                                                     r["extraction"]["counts"].__setitem__("attempted_recordings", 0)),
         "extraction_counts_inconsistent"),
        ("V3-06 weight off the optimiser grid", off_grid, "fold_weights_off_grid:MIX_T"),
        ("V3-07 slot rows all at the last clip", rows_at_last, "slot_accounting_inconsistent"),
        ("V3-07 slot accounting extra key", lambda r: a(r)["slot_accounting"].__setitem__("note", 1),
         "slot_accounting_malformed"),
        ("V3-07 training sessions above population", lambda r: a(r)["meta"]["folds"]["0"].__setitem__(
            "training_sessions", 10 ** 6), "fold_training_sessions_invalid"),
        ("V3-07 negative training cap", lambda r: a(r)["meta"]["folds"]["0"].__setitem__(
            "training_clean_cap", -1.0), "fold_training_numbers_invalid"),
        ("V3-07 queries absurdly high", lambda r: a(r).__setitem__("queries", 10 ** 9), "queries_invalid"),
        ("V3-07 negative modality MAE", lambda r: a(r)["mae_modality"]["CLEAN"]["POP"].__setitem__(
            min(a(r)["mae_modality"]["CLEAN"]["POP"], key=a(r)["mae_modality"]["CLEAN"]["POP"].get), -5.0),
         "worst_modality_not_rederived"),
        ("V3-07 modality keys renamed", lambda r: a(r)["mae_modality"]["CLEAN"].__setitem__(
            "POP", {f"m{i}": v for i, v in enumerate(a(r)["mae_modality"]["CLEAN"]["POP"].values())}),
         "worst_modality_not_rederived"),
        ("V3-07 worst modality extra key", lambda r: a(r)["worst_modality"].__setitem__("EXTRA", {}),
         "worst_modality_not_rederived"),
        ("V3-07 oracle regret absurdly high", lambda r: a(r)["participant_oracle_regret"].__setitem__("POP", 99.0),
         "oracle_regret_above_bound"),
        ("V3-07 extra analysis claim", lambda r: a(r).__setitem__("claim", "significant"), "analysis_keys_not_exact"),
        ("V3-07 extra decision claim", lambda r: r["E31C"]["decisions"].__setitem__("claim", "x"),
         "decision_keys_not_exact"),
        ("V3-07 extra contrast field", lambda r: a(r)["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"].__setitem__(
            "p_value", 0.01), "contrast_malformed:CLEAN_MIX_T_minus_PERSONAL"),
        ("V3-07 extra fold field", lambda r: a(r)["meta"]["folds"]["0"].__setitem__("note", 1),
         "fold_fields_not_exact"),
        ("V3-07 insufficient flag as 0", lambda r: a(r).__setitem__("insufficient_sessions", 0),
         "insufficient_flag_not_boolean"),
    ]


class Labels(unittest.TestCase):
    def test_decision_ladder(self):
        self.assertEqual(A.labels(_analysis())["label"], "mixture_reduces_max_regret")
        self.assertEqual(A.labels(_analysis(mr_mix=0.028, lo=0.001))["label"], "mixture_gain_below_practical_margin")
        self.assertEqual(A.labels(_analysis(clean_up=0.006))["label"], "mixture_gain_without_clean_safeguard")
        self.assertEqual(A.labels(_analysis(lo=-0.01, hi=-0.001))["label"], "tuned_shrinkage_better")
        self.assertEqual(A.labels(_analysis(lo=-0.01, hi=0.01))["label"], "max_regret_difference_inconclusive")
        self.assertEqual(A.labels(_analysis(trim=0.0))["label"], "trim_component_not_selected")

    def test_secondary_labels_and_predictions(self):
        d = A.labels(_analysis())
        self.assertEqual(d["label_fixed_clean"], "fixed_shrink_clean_noninferiority_not_shown")
        self.assertEqual(d["label_shrink"], "tuned_shrinkage_reduces_max_regret_vs_personal")
        self.assertEqual(d["label_negative_control"], "clean_fit_worse")
        self.assertTrue(d["predictions"]["P1_shrink_factor_between_0.3_and_0.9_all_folds"])
        self.assertTrue(d["predictions"]["P3_shrink_worst_condition_coherent"])

    def test_insufficient_path_carries_frozen_constants(self):
        out = A.evaluate([], {"folds": {}, "personal_parity_max_abs": 0.0, "query_key_sha256": "x"})
        self.assertTrue(out["insufficient_sessions"])
        self.assertEqual(out["frozen"], S31.FROZEN)
        self.assertEqual(A.labels(out)["label"], "insufficient_sessions")

    def test_scorer_constants_match_module(self):
        self.assertEqual(A.frozen(), S31.FROZEN)
        self.assertEqual(tuple(A.ARMS), S31.ARMS)
        self.assertEqual(tuple(A.POOLED), S31.POOLS)

    def test_scorer_pin_equals_freeze_lf_hash(self):
        b = (Path(A.__file__).parent / "FREEZE_E31C.md").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(b).hexdigest(), S31.PINNED_PROTOCOL_LF_SHA256)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=60, seed=42)
        cls.out = root / "out"
        cls.receipt = C31.run(root / "release", cls.out, mounted=False, workers=2)
        cls.pin = cls.receipt["protocol_lf_sha256"]
        cls.man = {"files": cls.receipt["code_files"], "sha256": cls.receipt["code_sha256"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _score(self, bundle):
        return S31.score(bundle, allow_fixture=True, expected_manifest=self.man, pinned_protocol=self.pin)

    def test_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        a = r["E31C"]["analysis"]
        self.assertLessEqual(a["meta"]["personal_parity_max_abs"], 1e-9)
        text = (self.out / C31.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertNotIn("P9001", text)

    def test_scores_cleanly_and_refuses_fixture_by_default(self):
        s = self._score(self.out)
        self.assertEqual(s["status"], "scored", s["problems"])
        self.assertEqual(s["derived"]["label"], self.receipt["E31C"]["decisions"]["label"])
        self.assertIn("code_binding_unavailable", S31.score(self.out, allow_fixture=True)["problems"])
        self.assertIn("mode_not_scorable", S31.score(self.out, pinned_protocol=self.pin)["problems"])

    def _tampered(self, mutate):
        d = Path(self.tmp.name) / f"t{np.random.default_rng().integers(10**9)}"
        shutil.copytree(self.out, d)
        r = json.loads((d / C31.REPORT).read_text(encoding="utf-8"))
        mutate(r)
        (d / C31.REPORT).write_text(json.dumps(r), encoding="utf-8")
        C31._seal(d)
        return self._score(d)["problems"]

    def _a(self, r):
        return r["E31C"]["analysis"]

    def test_tampering_detected(self):
        cases = {
            "fabricated label": (lambda r: r["E31C"]["decisions"].__setitem__("label", "mixture_reduces_max_regret")
                                 if r["E31C"]["decisions"]["label"] != "mixture_reduces_max_regret"
                                 else r["E31C"]["decisions"].__setitem__("label", "tuned_shrinkage_better"),
                                 "stored_label_differs_from_rederived"),
            "max regret": (lambda r: self._a(r)["max_regret"].__setitem__("MIX_T", 0.0), "max_regret_not_rederived"),
            "boolean parity": (lambda r: self._a(r)["meta"].__setitem__("personal_parity_max_abs", False),
                               "personal_parity_invalid"),
            "nan-like parity": (lambda r: self._a(r)["meta"].__setitem__("personal_parity_max_abs", 1.0),
                                "personal_parity_invalid"),
            "frozen": (lambda r: self._a(r)["frozen"].__setitem__("eps_train", 0.004), "frozen_constants_differ"),
            "interval": (lambda r: self._a(r)["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"].update(
                ci95=[r["E31C"]["analysis"]["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"]["mean"] + 0.5,
                      r["E31C"]["analysis"]["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"]["mean"] + 1.0],
                upper95_one_sided=r["E31C"]["analysis"]["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"]["mean"] + 0.75),
                "interval_excludes_mean:CLEAN_MIX_T_minus_PERSONAL"),
            "malformed interval": (lambda r: self._a(r)["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"].__setitem__(
                "ci95", [9.0, 9.5]), "contrast_malformed:CLEAN_MIX_T_minus_PERSONAL"),
            "weights": (lambda r: self._a(r)["meta"]["folds"]["0"]["weights"]["MIX_T"].__setitem__("TRIM1", 0.9),
                        "fold_weights_not_simplex:MIX_T"),
            "slot": (lambda r: self._a(r)["slot_accounting"].__setitem__("nominal_clips", 3),
                     "slot_accounting_inconsistent"),
            # acceptance C1 / C2 reproducers (independent review of 42ab32d)
            "sessions below 30": (lambda r: self._a(r).__setitem__("sessions", 5),
                                  "sessions_below_minimum_or_not_int"),
            "sessions not int": (lambda r: self._a(r).__setitem__("sessions", float(self._a(r)["sessions"])),
                                 "sessions_below_minimum_or_not_int"),
            "fold held sessions": (lambda r: self._a(r)["meta"]["folds"]["0"].__setitem__(
                "held_sessions", self._a(r)["meta"]["folds"]["0"]["held_sessions"] + 1),
                "fold_held_sessions_do_not_sum"),
            "slot rows sum": (lambda r: self._a(r)["slot_accounting"]["slot_row_counts"].__setitem__(
                "0", self._a(r)["slot_accounting"]["slot_row_counts"]["0"] + 3), "slot_accounting_inconsistent"),
            "perturbed above valid clips": (lambda r: self._a(r)["slot_accounting"].__setitem__("valid_clips", 0),
                                            "slot_accounting_inconsistent"),
            "unavailable inflated": (lambda r: self._a(r)["slot_accounting"].__setitem__(
                "unavailable_on_slot_but_observed_elsewhere", 10 ** 6), "slot_accounting_inconsistent"),
            "slot rows missing": (lambda r: self._a(r)["slot_accounting"].pop("slot_row_counts"),
                                  "slot_accounting_malformed"),
        }
        # LEVIATHAN section 4: impossible but internally summing receipts (score_e31c/3). Each mutation keeps every
        # /2 identity true; research/arena/challenger_a/leviathan/scorer_witnesses.py records that /2 scored them.
        cases |= {name: (mut, problem) for name, mut, problem in _leviathan_cases(self._a)}
        cases |= {name: (mut, problem) for name, mut, problem in _v3_cases(self._a)}
        for name, (mut, problem) in cases.items():
            with self.subTest(name):
                self.assertIn(problem, self._tampered(mut))

    def test_scorer_reports_its_own_file_hash(self):
        s = self._score(self.out)
        b = Path(S31.__file__).read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(s["scorer_file_lf_sha256"], hashlib.sha256(b).hexdigest())
        self.assertEqual(s["scorer"], "score_e31c/4")
        self.assertEqual(s["status"], "scored")
        self.assertEqual(s["mode"], "synthetic_fixture")
        self.assertEqual(s["disclosures"], [])

    def test_unreadable_sums_and_crashes_are_refusals(self):
        d = Path(self.tmp.name) / "nonutf8"
        shutil.copytree(self.out, d)
        (d / C31.SUMS).write_bytes(b"\xff\xfe broken")
        out = self._score(d)
        self.assertNotEqual(out["status"], "scored")
        self.assertIn("sha256sums_not_utf8", out["problems"])

    def test_scorer_never_raises_on_hostile_receipts(self):
        for name, mut, _ in _v3_cases(self._a):
            with self.subTest(name):
                self.assertIsInstance(self._tampered(mut), list)

    def test_population_contract_helper(self):
        ok = {"sessions": S31.E19_SESSIONS, "queries": S31.E19_QUERIES,
              "meta": {"query_key_sha256": S31.E19_QUERY_KEY_SHA256}}
        self.assertTrue(all(S31._e19_parity(ok).values()))
        self.assertFalse(all(S31._e19_parity(dict(ok, queries=4194)).values()))

    def test_scorer_coordinate_constant_matches_engine(self):
        self.assertEqual(S31.J_COORDS, A.J)
        self.assertEqual(S31.FROZEN["K"], A.K)

    def test_insufficient_path_frozen_check(self):
        def m(r):
            a = self._a(r)
            r["E31C"]["analysis"] = {"status": "computed", "insufficient_sessions": True, "sessions": 5,
                                     "frozen": dict(a["frozen"], margin=0.01), "meta": a["meta"]}
            r["E31C"]["decisions"] = A.labels(r["E31C"]["analysis"])
        self.assertIn("frozen_constants_differ", self._tampered(m))

    def test_insufficient_path_session_count_checked(self):
        """Acceptance C1: on the insufficient path, sessions must be an exact int below 30."""
        for bad in (True, 30.0, 45, None):
            def m(r, bad=bad):
                a = self._a(r)
                r["E31C"]["analysis"] = {"status": "computed", "insufficient_sessions": True, "frozen": a["frozen"],
                                         "meta": a["meta"]}
                if bad is not None:
                    r["E31C"]["analysis"]["sessions"] = bad
                r["E31C"]["decisions"] = A.labels(r["E31C"]["analysis"])
            with self.subTest(sessions=bad):
                self.assertIn("insufficient_sessions_not_rederived", self._tampered(m))

    def test_bundle_hash_mismatch_detected(self):
        d = Path(self.tmp.name) / "hm"
        shutil.copytree(self.out, d)
        p = d / C31.COVERAGE
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assertIn(f"artifact_hash_mismatch:{C31.COVERAGE}", self._score(d)["problems"])

    def test_deepcopy_rescore_is_stable(self):
        a = copy.deepcopy(self.receipt["E31C"]["analysis"])
        self.assertEqual(A.labels(a), self.receipt["E31C"]["decisions"])


if __name__ == "__main__":
    unittest.main()
