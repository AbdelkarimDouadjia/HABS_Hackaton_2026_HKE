"""Comprehensive adversarial unit, regression, leakage, BDF extraction, fractional-fs,
Day-2 fairness, scorer None-safety, privacy, and golden M0-M12 parity tests for M13/M14."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy import optimize
from threadpoolctl import threadpool_limits

from . import calibration as cal, robust_rest_eb, runner, score_m13, session_models as sm, session_rest as srest, session_study as study
from .extract import Recording
from .test_pipeline import synthetic


class M13Checks(unittest.TestCase):
    def setUp(self):
        self.cfg = runner.protocol() | sm.protocol()
        self.frame = synthetic()
        self.frame["rest_amplitude"] = self.frame.participant_id.str.split("-").str[-1].astype(float) / 10.0
        for rc in robust_rest_eb.REST_FEATURE_COLS:
            self.frame[rc] = self.frame["rest_amplitude"] * 0.5

    def test_laplace_and_huber_eb_exact_optimality_and_edge_cases(self):
        rng = np.random.default_rng(7)
        for n in (1, 3, 5, 8):
            r = rng.standard_cauchy(n) * 0.3 + rng.normal(0, 1, n)
            mu = float(rng.normal(0, 1))
            lam = float(10 ** rng.uniform(-1, 1.5))
            est = robust_rest_eb.laplace_eb_1d(r, mu, lam)
            obj = lambda t: float(np.sum(np.abs(r - t)) + 0.5 * lam * (t - mu) ** 2)
            opt = optimize.minimize_scalar(obj, bounds=(min(mu, r.min()) - 4, max(mu, r.max()) + 4), method="bounded")
            self.assertAlmostEqual(est, float(opt.x), places=5)

            est_h = robust_rest_eb.huber_eb_1d(r, mu, lam, 1.0)
            def obj_h(t):
                d = np.abs(r - t)
                phi = np.where(d <= 1.0, 0.5 * d ** 2, d - 0.5)
                return float(np.sum(phi) + 0.5 * lam * (t - mu) ** 2)
            opt_h = optimize.minimize_scalar(obj_h, bounds=(min(mu, r.min()) - 4, max(mu, r.max()) + 4), method="bounded")
            self.assertAlmostEqual(est_h, float(opt_h.x), places=5)

        self.assertEqual(robust_rest_eb.laplace_eb_1d(np.array([]), 0.7, 2.0), 0.7)
        self.assertEqual(robust_rest_eb.laplace_eb_1d(np.array([np.nan, np.inf]), -0.4, 2.0), -0.4)
        self.assertEqual(robust_rest_eb.laplace_eb_1d(np.array([1.0, 2.0]), 0.3, np.inf), 0.3)
        self.assertAlmostEqual(robust_rest_eb.laplace_eb_1d(np.array([1.1, 1e6]), 1.0, 4.0), 1.1, places=12)
        self.assertAlmostEqual(robust_rest_eb.huber_eb_1d(np.array([1.0, 3.0]), 0.0, 2.0, np.inf), 1.0, places=12)

    def test_1d_robust_prior_rejects_pure_noise_even_with_constant_bias(self):
        """Regression test (Probe A): pure-noise x must NOT pass via constant residual bias b0."""
        rng = np.random.default_rng(42)
        pids = np.array([f"P{i:03d}" for i in range(80)])
        for bias in (0.0, 0.25, -0.60):
            x_noise = rng.normal(0, 1, 80)
            y_biased = rng.normal(bias, 0.5, 80)
            _, _, b0, b1, used = robust_rest_eb._fit_1d_robust_prior(x_noise, y_biased, pids)
            self.assertFalse(used, f"Noise predictor falsely accepted at bias={bias} (b0={b0}, b1={b1})")
            self.assertEqual((b0, b1), (0.0, 0.0))

        # True linear signal MUST still be accepted cleanly
        x_sig = rng.normal(0, 1, 80)
        y_sig = 0.2 + 0.9 * x_sig + rng.normal(0, 0.25, 80)
        _, _, _, b1_sig, used_sig = robust_rest_eb._fit_1d_robust_prior(x_sig, y_sig, pids)
        self.assertTrue(used_sig)
        self.assertGreater(b1_sig, 0.5)

    def test_no_eye_in_rest_specs_or_multimodal_keys(self):
        for k in (*robust_rest_eb.REST_FEATURE_COLS, *srest.MULTIMODAL_KEYS, *robust_rest_eb.FULL_REST_SPECS.keys()):
            low = k.lower()
            self.assertNotIn("pupil", low)
            self.assertNotIn("eye", low)
            self.assertNotIn("gaze", low)

    def test_real_bdf_multimodal_rest_fractional_fs_ambiguity_and_zero_eye(self):
        """Regression tests (Probe C): integer + fractional sampling rates, duplicate-stream rejection,
        corrupt single-modality isolation, zero-eye guarantee, and chronology enforcement."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rec = Recording(root, root / "P1_day-2_task-emotion-video_multimodal.bdf", root / "test.json",
                            [{"participant_id": "P1", "day": 2}])
            bdf, mapping = srest.paths(rec)
            mapping.write_text(json.dumps({
                "stream_map": {
                    "body": {
                        "Resp": {"channel_indices": [0]},
                        "ECG": {"channel_indices": [1]},
                        "GSR": {"channel_indices": [2]},
                        "gaze": {"channel_indices": [999]},
                    }
                }
            }))
            meta = {
                "dataset_export": {
                    "participant_id": "P1", "day": "day2",
                    "segments": {
                        "resting-state": {"file": bdf.name, "record_map": mapping.name, "duration_s": 70, "metadata_time_origin_s": 0},
                        "emotion-video": {"metadata_time_origin_s": 72},
                    },
                },
                "events": [{"trial_type": "emotion_video", "onset_s": 73}],
            }
            rec.metadata.write_text(json.dumps(meta))
            fs = 250
            t = np.arange(70 * fs) / fs
            resp_sig = np.sin(2 * np.pi * 0.25 * t)
            ecg_sig = np.zeros_like(t)
            for beat in range(1, 70):
                idx = beat * fs
                ecg_sig[idx - 3 : idx + 4] = np.array([100, 300, 800, 1200, 800, 300, 100])
            ecg_sig += 5.0 * np.sin(2 * np.pi * 10 * t)
            gsr_sig = (0.2 + 0.3 * np.sin(2 * np.pi * 0.05 * t) + 0.05 * np.sin(2 * np.pi * 0.2 * t)) * 1e6
            headers = [
                pyedflib.highlevel.make_signal_header("Resp", dimension="AU", sample_frequency=fs, physical_min=-2, physical_max=2),
                pyedflib.highlevel.make_signal_header("ECG", dimension="uV", sample_frequency=fs, physical_min=-2000, physical_max=2000),
                pyedflib.highlevel.make_signal_header("GSR", dimension="uV", sample_frequency=fs, physical_min=-2000000, physical_max=2000000),
            ]
            pyedflib.highlevel.write_edf(str(bdf), [resp_sig, ecg_sig, gsr_sig], headers)

            amp, status = srest.amplitude(rec, self.cfg)
            mrest, mcounts = srest.multimodal(rec, self.cfg)
            self.assertEqual(status, "usable")
            self.assertAlmostEqual(mrest["rest_resp_log_amplitude"], amp, places=12)
            self.assertTrue(np.isfinite(mrest["rest_rr_mad"]))
            self.assertTrue(np.isfinite(mrest["rest_eda_std"]))
            self.assertTrue(np.isnan(mrest["rest_clean_0_1_relative"]))
            self.assertEqual(mcounts.get("rest_multimodal_eda_usable_sessions"), 1)

            # Duplicate ambiguous stream across groups must be rejected (matching amplitude())
            mapping.write_text(json.dumps({
                "stream_map": {
                    "body_a": {"Resp": {"channel_indices": [0]}, "ECG": {"channel_indices": [1]}, "GSR": {"channel_indices": [2]}},
                    "body_b": {"Resp": {"channel_indices": [0]}},
                }
            }))
            amb_mrest, _ = srest.multimodal(rec, self.cfg)
            self.assertTrue(np.isnan(amb_mrest["rest_resp_log_amplitude"]))
            self.assertTrue(np.isfinite(amb_mrest["rest_rr_mad"]))
            self.assertTrue(np.isfinite(amb_mrest["rest_eda_std"]))

            # Fractional sampling rate (64.5 Hz via 2-second record duration: 129 samples / 2s = 64.5 Hz)
            rec2 = Recording(root, root / "P2_day-2_task-emotion-video_multimodal.bdf", root / "test2.json",
                             [{"participant_id": "P2", "day": 2}])
            bdf2, map2 = srest.paths(rec2)
            map2.write_text(json.dumps({"stream_map": {"body": {"GSR": {"channel_indices": [0]}}}}))
            meta2 = copy.deepcopy(meta)
            meta2["dataset_export"]["participant_id"] = "P2"
            meta2["dataset_export"]["segments"]["resting-state"].update({"file": bdf2.name, "record_map": map2.name, "duration_s": 70})
            rec2.metadata.write_text(json.dumps(meta2))
            fs_frac = 64.5
            n_frac = int(70 * fs_frac)
            t2 = np.arange(n_frac) / fs_frac
            gsr2 = (0.2 + 0.3 * np.sin(2 * np.pi * 0.05 * t2) + 0.05 * np.sin(2 * np.pi * 0.2 * t2)) * 1e6
            with pyedflib.EdfWriter(str(bdf2), 1, file_type=pyedflib.FILETYPE_BDFPLUS) as w:
                w.setDatarecordDuration(2.0)  # 2.0 s per record -> 129 samples/record = 64.5 Hz exact!
                w.setSignalHeader(0, {"label": "GSR", "dimension": "uV", "sample_frequency": 64.5,
                                      "physical_min": -2000000, "physical_max": 2000000,
                                      "digital_min": -8388608, "digital_max": 8388607, "transducer": "", "prefilter": ""})
                w.writeSamples([gsr2])
            frac_mrest, frac_counts = srest.multimodal(rec2, self.cfg)
            self.assertTrue(np.isfinite(frac_mrest["rest_eda_std"]), "Fractional fs=64.5 Hz EDA was silently dropped!")
            self.assertEqual(frac_counts.get("rest_multimodal_eda_usable_sessions"), 1)

            # Chronology violation rejects ALL multimodal resting features cleanly
            meta["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"] = 60
            rec.metadata.write_text(json.dumps(meta))
            bad_mrest, bad_counts = srest.multimodal(rec, self.cfg)
            self.assertTrue(all(np.isnan(v) for v in bad_mrest.values()))
            self.assertEqual(bad_counts.get("rest_multimodal_chronology_invalid_sessions"), 1)

    def test_train_calibrators_strict_day2_scope_and_zero_held_leakage(self):
        """Day 1 rows in outer must NOT alter train_m13_calibrators (strictly matched to M7/M10)."""
        from functools import partial
        from .median_baseline import common_median, select_alphas

        f = self.frame.copy()
        train = f[f.participant_id.ne("fixture-0")].copy()
        held = f[f.participant_id.eq("fixture-0")].copy()
        mask = pd.Series(True, index=f.index)
        with threadpool_limits(limits=1):
            alphas, _ = select_alphas(train, self.cfg)
            base = partial(common_median, alphas=alphas)
            _, scale, _ = sm.predictions(train, held, self.cfg, "pre_video", False, base)
            r1, u1, r1b, u1b = robust_rest_eb.train_m13_calibrators(
                train, mask, self.cfg, "pre_video", False, scale, base,
                folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=sm.sessions, eb_penalty_fn=sm.eb_penalty,
            )
            # Perturb resting features on Day 1 rows only -> Day-2 calibrators must be unchanged!
            train_d1_mod = train.copy()
            train_d1_mod.loc[train_d1_mod.day.eq(1), list(robust_rest_eb.REST_FEATURE_COLS)] = 99999.0
            r2, u2, r2b, u2b = robust_rest_eb.train_m13_calibrators(
                train_d1_mod, mask, self.cfg, "pre_video", False, scale, base,
                folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=sm.sessions, eb_penalty_fn=sm.eb_penalty,
            )
        self.assertEqual(r1, r2)
        self.assertEqual(u1, u2)
        self.assertEqual(r1b, r2b)
        self.assertEqual(u1b, u2b)

    def test_session_study_m13_m14_invariants_privacy_and_conditional_8arms(self):
        f = self.frame.copy()
        f.loc[f.participant_id.eq("fixture-0"), ["rest_amplitude", *robust_rest_eb.REST_FEATURE_COLS]] = np.nan
        with threadpool_limits(limits=1):
            r = study.evaluate(f, self.cfg, "pre_video", "held_id", False)
            r_cond = study.evaluate(f, self.cfg, "observed_context_and_quality", "held_id", True)
        self.assertTrue(r["all_folds_scored"])
        five = r["budgets"]["5"]["overall"]
        self.assertEqual(set(five["mae"]), set(sm.ARMS))
        for pair in ("M10-M13", "M7-M13", "M3-M13", "M10-M14", "M13-M14"):
            self.assertIn(pair, five["comparisons"])
        self.assertTrue(all(fit["m13_arms"] for fit in r["fits"]))
        doc = json.dumps(r, allow_nan=False)
        self.assertNotIn("fixture-0", doc)
        self.assertNotIn('"participant_id"', doc)
        for col in ("rest_amplitude", *robust_rest_eb.REST_FEATURE_COLS):
            self.assertNotIn(f'"{col}"', doc)

        # Conditional task stays strictly 8 arms
        self.assertEqual(set(r_cond["budgets"]["5"]["overall"]["mae"]), {"M0", "full", "M1", "M2", "M3", "M4", "M5", "M6"})
        self.assertTrue(all(not fit["m13_arms"] for fit in r_cond["fits"]))

    def test_score_m13_mechanical_gates_none_safety_and_privacy(self):
        """Regression test (Probe B): None/missing values must never crash; privacy & parity enforced."""
        def make_node(m7=1.045, m10=1.029, m11=1.117, m13=1.015, pct10=1.36, pct7=2.87, lcb=0.01, clip_lcb=0.008):
            base_mae = {arm: 1.05 for arm in score_m13.PRIOR_ARMS}
            base_mae["M7"], base_mae["M10"], base_mae["M11"] = m7, m10, m11
            cmp_base = {
                "M7-M10": {"gain": m7 - m10, "percent": 1.5, "id_ci95": [0.009, 0.021], "loo_range": [0.01, 0.02],
                           "improved": 63, "worsened": 15, "id_clip": {"ci95": [0.004, 0.025]}},
            }
            old_node = {"status": "scored", "query_key_sha256": "abc123", "mae": dict(base_mae), "comparisons": copy.deepcopy(cmp_base)}
            new_mae = dict(base_mae) | {"M13": m13, "M14": m13 + 0.002}
            new_cmp = copy.deepcopy(cmp_base) | {
                "M10-M13": {"gain": m10 - m13, "percent": pct10, "id_ci95": [lcb, lcb + 0.02], "loo_range": [0.008, 0.02],
                            "improved": 55, "worsened": 23, "id_clip": {"ci95": [clip_lcb, clip_lcb + 0.02]}},
                "M7-M13": {"gain": m7 - m13, "percent": pct7, "id_ci95": [0.02, 0.04], "loo_range": [0.02, 0.04],
                           "improved": 66, "worsened": 12, "id_clip": {"ci95": [0.015, 0.045]}},
                "M3-M13": {"gain": 0.085, "percent": 7.7, "id_ci95": [0.06, 0.11], "loo_range": [0.06, 0.10],
                           "improved": 72, "worsened": 6, "id_clip": {"ci95": [0.05, 0.12]}},
                "M13-M14": {"gain": -0.002, "percent": -0.2, "id_ci95": [-0.005, 0.001], "loo_range": [-0.003, -0.001],
                            "improved": 36, "worsened": 42},
                "M10-M14": {"gain": m10 - (m13 + 0.002), "percent": 1.1, "id_ci95": [0.005, 0.02], "loo_range": [0.005, 0.02],
                            "improved": 52, "worsened": 26},
                "M7-M14": {"gain": m7 - (m13 + 0.002), "percent": 2.6, "id_ci95": [0.018, 0.038], "loo_range": [0.018, 0.038],
                           "improved": 64, "worsened": 14},
            }
            new_node = {"status": "scored", "query_key_sha256": "abc123", "mae": new_mae, "comparisons": new_cmp}
            return old_node, new_node

        old_doc, new_doc = {}, {}
        for d, p in (("held_id", "strict"), ("held_clip", "strict"), ("held_theme", "strict"),
                     ("held_id", "available"), ("all_days_held_id", "strict")):
            o_ov, n_ov = make_node()
            o_ne, n_ne = make_node()
            o_ch, n_ch = make_node(m7=1.181, m10=1.171, m11=1.161, m13=1.150)
            o_ee, n_ee = make_node(m7=0.697, m10=0.678, m11=0.850, m13=0.675)
            o_ed, n_ed = make_node(m7=1.634, m10=1.636, m11=1.633, m13=1.590)
            o_st, n_st = make_node()
            o_b0, n_b0 = make_node()
            k = f"session/pre_video/{d}/{p}"
            old_doc[k] = {"matched": {"budgets": {"5": {"overall": o_ov, "no_eye": o_ne, "changes": o_ch, "EEG": o_ee, "EDA": o_ed,
                                                        "strata": {"excluding_design_cohort": o_st}},
                                                  "0": {"overall": o_b0}}, "fits": [{"fold": 0}]}}
            new_doc[k] = {"matched": {"budgets": {"5": {"overall": n_ov, "no_eye": n_ne, "changes": n_ch, "EEG": n_ee, "EDA": n_ed,
                                                        "strata": {"excluding_design_cohort": n_st}},
                                                  "0": {"overall": n_b0}},
                                      "fits": [{"fold": 0, "m13_arms": True, "m13_rest_fitted_coords": 5}]}}

        code = {"robust_rest_eb.py": "a" * 64, "session_models.py": "b" * 64}
        new_doc["code_sha256"] = dict(code)
        res_pass = score_m13.score_receipts(new_doc, old_doc, raw_new_text=json.dumps(new_doc), expected_code=code)
        self.assertTrue(res_pass["run_valid"])
        self.assertTrue(res_pass["label_A_beats_M10"])
        self.assertTrue(res_pass["label_B_champion_beats_M7_2pct"])

        # None in id_ci95 / loo_range / mae must cleanly return False without TypeError!
        none_doc = copy.deepcopy(new_doc)
        none_doc["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["overall"]["comparisons"]["M10-M13"]["id_ci95"] = [None, None]
        none_doc["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["overall"]["comparisons"]["M10-M13"]["loo_range"] = [None, None]
        none_doc["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["EEG"]["mae"]["M13"] = None
        res_none = score_m13.score_receipts(none_doc, old_doc, expected_code=code)
        self.assertFalse(res_none["run_valid"])  # freeze validity rule 5: missing or None counts as invalid
        self.assertFalse(res_none["label_A_beats_M10"])
        self.assertFalse(res_none["label_B_champion_beats_M7_2pct"])

        # M10 MAE drift > 1e-12 invalidates run
        bad_par = copy.deepcopy(new_doc)
        bad_par["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["overall"]["mae"]["M10"] += 2e-12
        self.assertFalse(score_m13.score_receipts(bad_par, old_doc, expected_code=code)["run_valid"])

        # Code provenance: a missing manifest, a changed file hash or an extra file invalidates the run
        self.assertFalse(score_m13.score_receipts(new_doc, old_doc)["run_valid"])
        self.assertFalse(score_m13.score_receipts(new_doc, old_doc, expected_code=code | {"session_models.py": "c" * 64})["run_valid"])
        extra = copy.deepcopy(new_doc)
        extra["code_sha256"]["unreviewed.py"] = "d" * 64
        self.assertFalse(score_m13.score_receipts(extra, old_doc, expected_code=code)["run_valid"])

        # Rule 3 (amended): the null guard rejecting every rest prior in a fold is a result, not an invalid run
        no_rest = copy.deepcopy(new_doc)
        no_rest["session/pre_video/held_id/strict"]["matched"]["fits"][0]["m13_rest_fitted_coords"] = 0
        self.assertTrue(score_m13.score_receipts(no_rest, old_doc, expected_code=code)["run_valid"])
        no_arm = copy.deepcopy(new_doc)
        no_arm["session/pre_video/held_id/strict"]["matched"]["fits"][0]["m13_arms"] = False
        self.assertFalse(score_m13.score_receipts(no_arm, old_doc, expected_code=code)["run_valid"])

        # Parity now also covers the all-days overall cell
        bad_all = copy.deepcopy(new_doc)
        bad_all["session/pre_video/all_days_held_id/strict"]["matched"]["budgets"]["5"]["overall"]["mae"]["M7"] += 2e-12
        self.assertFalse(score_m13.score_receipts(bad_all, old_doc, expected_code=code)["run_valid"])
        # None in a nested container must not crash
        crash = copy.deepcopy(new_doc)
        crash["session/pre_video/held_clip/strict"]["matched"]["budgets"]["5"]["overall"]["comparisons"] = None
        self.assertFalse(score_m13.score_receipts(crash, old_doc, expected_code=code)["run_valid"])

        # Privacy leak invalidates run
        self.assertFalse(score_m13.score_receipts(new_doc, old_doc, raw_new_text='{"rest_eda_std": 0.1}', expected_code=code)["run_valid"])

        # Changes fail gate 7 if M13 > M11 (fails to repair M10's adaptive change degradation)
        bad_chg = copy.deepcopy(new_doc)
        bad_chg["session/pre_video/held_id/strict"]["matched"]["budgets"]["5"]["changes"]["mae"]["M13"] = 1.165
        res_chg = score_m13.score_receipts(bad_chg, old_doc, expected_code=code)
        self.assertTrue(res_chg["run_valid"])
        self.assertFalse(res_chg["label_A_gates"]["7_changes_repaired_and_eeg_beats_M7"])

    def test_rest_extractor_failure_never_drops_a_recording(self):
        """An exception inside session_rest.multimodal must leave the recording (and M0-M12) intact."""
        from unittest import mock
        rows = [{"participant_id": "x", "order": 1}, {"participant_id": "x", "order": 2}]
        cfg = {"session_experiment": {"rest_window_seconds": [5, 65]}}  # non-empty: the rest block runs
        for exc in (AssertionError("boom"), FloatingPointError("boom"), MemoryError()):
            with (mock.patch.object(runner, "extract", return_value=([dict(r) for r in rows], {}, None)),
                  mock.patch.object(runner.session_rest, "amplitude", return_value=(0.5, "usable")),
                  mock.patch.object(runner.session_rest, "multimodal", side_effect=exc)):
                frame, counts, _ = runner.measure(object(), cfg)
            self.assertEqual(len(frame), 2)
            self.assertEqual(counts.get("successful_recordings"), 1)
            self.assertEqual(counts.get("rest_multimodal_exception_sessions"), 1)
            for row in frame:
                self.assertEqual(row["rest_amplitude"], 0.5)
                self.assertTrue(all(np.isnan(row[k]) for k in runner.session_rest.MULTIMODAL_KEYS))


if __name__ == "__main__":
    unittest.main()
