"""Comprehensive unit, adversarial, and synthetic BDF end-to-end tests for Campaign E22.

Fixtures verify software mechanics, invariants, statistical controls, and fail-closed scorer only;
they carry no empirical HABS weight. Written with unittest.TestCase for compatibility with both
pytest and python -m unittest.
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

from physiotrust import campaign_e13 as C13
from physiotrust import campaign_e16 as C16
from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e22 as C22
from physiotrust import campaign_e6_e7 as C67
from physiotrust import engine as E
from physiotrust import receipt_contract as RC
from physiotrust import score_e22 as S22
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


def _make_prov_doc(receipt_path: Path, receipt: dict, *, sha_override: str | None = None) -> dict:
    rec_sha = sha_override or hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    return {
        "schema_version": RC.PROVENANCE_VERSION,
        "provenance_source": RC.TRUSTED_PROVENANCE_SOURCE,
        "campaign_id": "E22",
        "execution_revision": "4b5306ddb1d23f747b119d7cf948e44d2c6a6996",
        "protocol_lf_sha256": S22.PINNED_PROTOCOL_LF_SHA256,
        "code_sha256": C22.code_manifest()["sha256"],
        "scorer_revision": S22.SCORER_REVISION,
        "authorized_population_scope": RC.AUTHORIZED_POPULATION_SCOPE,
        "organizer_job_id": "habs-job-e22-synth",
        "organizer_workflow_run_id": "20261205001",
        "required_stages_completed": True,
        "sha256sums_verified": True,
        "independent_validation_decision": "GO_TECHNICAL",
        "artifact_sha256": {"receipt": rec_sha},
    }


def _rewrite_sha256sums(out_dir: Path, receipt_name: str, cov_name: str) -> Path:
    sums = "".join(
        f"{hashlib.sha256((out_dir / n).read_bytes()).hexdigest()}  {n}\n"
        for n in (receipt_name, cov_name)
    )
    sp = out_dir / "SHA256SUMS.txt"
    sp.write_text(sums, encoding="utf-8")
    return sp


class UnitsE22(unittest.TestCase):
    def test_heavy_tailed_vs_light_tailed_multimodal_benchmark(self):
        """Mirror E19 EEG cov~0.999 vs EDA cov~0.93/high-ISC structure and verify C1 & C2 vs E19 & NC_INVERTED."""
        rng = np.random.default_rng(20261205)
        n_fit = 3000
        n_cal = 60
        n_held = 180
        q_len = 38

        def sample_errors(n_rows: int) -> np.ndarray:
            e = np.empty((n_rows, C22.J), dtype=float)
            # 4 EEG: bounded light-tailed
            e[:, 0:4] = rng.uniform(0.1, 1.4, size=(n_rows, 4))
            # 2 ECG: moderate Gaussian
            e[:, 4:6] = np.abs(rng.normal(0.0, 0.7, size=(n_rows, 2)))
            # 2 EDA: heavy-tailed outlier mixture (12% exponential tail)
            heavy = rng.random((n_rows, 2)) < 0.12
            e[:, 6:8] = np.where(
                heavy,
                2.5 + rng.exponential(3.5, size=(n_rows, 2)),
                np.abs(rng.normal(0.0, 0.35, size=(n_rows, 2))),
            )
            # 2 Respiration: moderate Gaussian
            e[:, 8:10] = np.abs(rng.normal(0.0, 0.8, size=(n_rows, 2)))
            return e

        fit_e = sample_errors(n_fit)
        sig_base = np.array([1.2, 1.2, 1.2, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
        r_fit = fit_e / sig_base
        c_fit = np.median(r_fit, axis=0)
        lag = C22.solve_lagrangian_tail_weights(r_fit, sig_base, c_fit)

        self.assertFalse(lag["fallback_used"])
        self.assertLess(lag["budget_error"], 1e-9)
        alphas = np.asarray(lag["alphas"], dtype=float)
        w_star = np.asarray(lag["w_star"], dtype=float)
        self.assertTrue(np.all(alphas >= C22.ALPHA_LO - 1e-12))
        self.assertTrue(np.all(alphas <= C22.ALPHA_HI + 1e-12))
        self.assertAlmostEqual(float(np.mean(alphas)), C22.ALPHA_UNIFORM, places=8)
        # Heavy-tailed EDA coords (6, 7) must receive larger tail budget & larger tail weights than light EEG (0..3)
        self.assertGreater(float(np.mean(alphas[6:8])), float(np.mean(alphas[0:4])))
        self.assertGreater(float(np.mean(w_star[6:8])), float(np.mean(w_star[0:4])))

        cal_sessions = [sample_errors(q_len) for _ in range(n_cal)]
        held_sessions = [sample_errors(q_len) for _ in range(n_held)]
        # For C2 adaptive, simulate causal earlier stop giving 12% lower residual scale when k_stop <= 10
        cal_sessions_c2 = [s * 0.90 for s in cal_sessions]
        held_sessions_c2 = [s * 0.90 for s in held_sessions]

        def eval_bench(cal_list, held_list, scale_vec):
            bags = {}
            for idx_c, err_c in enumerate(cal_list):
                ms = C19.joint_max_score(err_c, sig_base, scale_vec)
                bags[f"CAL_{idx_c:03d}"] = ms.tolist()
            q_res = C19.session_fraction_quantile(bags, epsilon=0.20, delta=0.10)
            q_cal = q_res["q"]
            hw = q_cal * sig_base * scale_vec
            sf_hits = []
            wids = []
            iscs = []
            cov_mats = []
            for err_h in held_list:
                cov = (err_h <= hw).astype(float)
                cov_mats.append(cov)
                sf_hits.append(1.0 if float(np.mean(np.all(cov == 1.0, axis=1))) >= 0.80 else 0.0)
                wids.append(float(np.mean(2.0 * hw)))
                iscs.append(float(np.mean(2.0 * hw + 20.0 * np.maximum(0.0, err_h - hw))))
            cov_all = np.mean(np.vstack(cov_mats), axis=0)
            return {
                "sf": float(np.mean(sf_hits)),
                "wid": float(np.mean(wids)),
                "isc": float(np.mean(iscs)),
                "wids_arr": np.asarray(wids),
                "iscs_arr": np.asarray(iscs),
                "eeg_cov": float(np.mean(cov_all[0:4])),
                "eda_cov": float(np.mean(cov_all[6:8])),
                "worst_cov": float(np.min(cov_all)),
            }

        res_e19 = eval_bench(cal_sessions, held_sessions, c_fit)
        res_c1 = eval_bench(cal_sessions, held_sessions, c_fit * w_star)
        res_c2 = eval_bench(cal_sessions_c2, held_sessions_c2, c_fit * w_star)
        res_nc = eval_bench(cal_sessions, held_sessions, c_fit * (1.0 / w_star))

        self.assertGreater(res_e19["eeg_cov"], 0.995)
        self.assertLess(res_e19["eda_cov"], 0.96)
        self.assertGreaterEqual(res_c1["sf"], 0.88)
        self.assertGreaterEqual(res_c2["sf"], 0.88)
        self.assertLessEqual(res_c1["wid"] / res_e19["wid"], 0.85)
        self.assertLessEqual(res_c1["isc"] / res_e19["isc"], 0.85)
        self.assertLessEqual(res_c2["wid"] / res_e19["wid"], 0.85)
        self.assertLessEqual(res_c2["isc"] / res_e19["isc"], 0.85)
        self.assertGreaterEqual(res_c1["worst_cov"], res_e19["worst_cov"] - 0.02)
        self.assertGreaterEqual(res_c2["worst_cov"], res_e19["worst_cov"] - 0.02)
        # NC_INVERTED_TAIL_WEIGHTS must be strictly worse than C1
        self.assertGreater(res_nc["wid"], res_c1["wid"])
        self.assertGreater(res_nc["isc"], res_c1["isc"])

    def test_degenerate_and_zero_residual_safe_fallbacks(self):
        r_zero = np.zeros((100, C22.J), dtype=float)
        sig = np.ones(C22.J, dtype=float)
        res_zero = C22.solve_lagrangian_tail_weights(r_zero, sig)
        self.assertTrue(res_zero["fallback_used"])
        self.assertEqual(res_zero["w_star"], [1.0] * C22.J)

        # Partial degeneracy: 2 coordinates zero/NaN, remaining 8 valid
        rng = np.random.default_rng(11)
        r_mix = np.abs(rng.normal(0.0, 1.0, size=(200, C22.J)))
        r_mix[:, 0] = 0.0
        r_mix[:, 1] = np.nan
        res_mix = C22.solve_lagrangian_tail_weights(r_mix, sig)
        self.assertTrue(res_mix["fallback_used"])
        self.assertEqual(sorted(res_mix["degenerate_coords"]), [0, 1])
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in res_mix["w_star"]))

    def test_fit_only_isolation_cal_and_held_mutations_zero_diff(self):
        frame = synthetic_cohort(n_people=24, clips=16, seed=321)
        frame["cohort"] = "2"
        cfg = E.config()
        outer = sm.folds(frame, C22.study.OUTER_FOLDS, "session-outer", cfg["seed"])
        f0 = sorted(outer.unique())[0]
        train, held = frame[outer != f0].copy(), frame[outer == f0].copy()
        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0].copy(), train[split == 0].copy()

        base_fit_params = C22.fit_tail_and_stop_params(fit, cfg)
        base_a = C22.analyse(frame)

        # Permute and heavily corrupt CAL and HELD targets/ratings while keeping FIT identical
        rng = np.random.default_rng(999)
        frame_mut = frame.copy()
        cal_mask = frame_mut.index.isin(cal_.index)
        held_mask = frame_mut.index.isin(held.index)
        for col in E.TARGETS:
            frame_mut.loc[cal_mask, col] = rng.normal(50.0, 20.0, size=int(cal_mask.sum()))
            frame_mut.loc[held_mask, col] = rng.normal(-40.0, 15.0, size=int(held_mask.sum()))

        train_mut = frame_mut[outer != f0]
        fit_mut = train_mut[split != 0]
        mut_fit_params = C22.fit_tail_and_stop_params(fit_mut, cfg)
        mut_a = C22.analyse(frame_mut)

        w_diff = float(np.max(np.abs(base_fit_params["w_star"] - mut_fit_params["w_star"])))
        tau_diff = abs(float(base_fit_params["tau_stop"]) - float(mut_fit_params["tau_stop"]))
        self.assertEqual(w_diff, 0.0)
        self.assertEqual(tau_diff, 0.0)

        w_a_diff = float(
            np.max(
                np.abs(
                    np.asarray(base_a["fit_tail_params_by_fold"][0]["w_star"])
                    - np.asarray(mut_a["fit_tail_params_by_fold"][0]["w_star"])
                )
            )
        )
        t_a_diff = abs(
            float(base_a["fit_tail_params_by_fold"][0]["tau_stop"])
            - float(mut_a["fit_tail_params_by_fold"][0]["tau_stop"])
        )
        self.assertEqual(w_a_diff, 0.0)
        self.assertEqual(t_a_diff, 0.0)

    def test_c2_causal_prefix_invariance_on_live_session(self):
        audit = C22.run_causal_perturbation_audit_e22(seed=20261205)
        self.assertTrue(audit["all_invariant"])

        frame = synthetic_cohort(n_people=20, clips=16, seed=777)
        frame["cohort"] = "2"
        cfg = E.config()
        outer = sm.folds(frame, C22.study.OUTER_FOLDS, "session-outer", cfg["seed"])
        f0 = sorted(outer.unique())[0]
        train, held = frame[outer != f0], frame[outer == f0]
        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit = train[split != 0]

        pop, _, _, _ = C13.fit_fold(train, cfg)
        pop_s = C67.DayPopulation(fit, cfg, C22.DAY)
        units = np.asarray(pop_s.scale, float) / np.asarray(pop.scale, float)
        fp = C22.fit_tail_and_stop_params(fit, cfg)
        residual_h, _ = pop_s.residualize(held)
        stim_h = pd.Series(True, index=held.index)
        sup_h, q_h = next(C67.day_sessions(held, stim_h, stim_h, True, target_day=C22.DAY))
        q_h = q_h[residual_h.loc[q_h.index].notna().any(axis=1)]

        # Ensure stopping happens strictly before 10 so order > k_stop actually exists
        res_audit = C22.audit_live_c2_prefix_invariance(
            pop_s,
            sup_h,
            q_h,
            residual_h,
            fp["tau"],
            fp["tau_raw"],
            tau_stop=10.0,  # triggers early stop at k_stop = 3 -> orders 4..10 exist and are corrupted
            q_cal=2.0,
            w_star=fp["w_star"],
            c=fp["c"],
            units=units,
        )
        self.assertEqual(res_audit["k_stop"], 3)
        self.assertEqual(res_audit["k_stop_diff"], 0)
        self.assertEqual(res_audit["pred_max_abs_diff"], 0.0)
        self.assertEqual(res_audit["half_width_max_abs_diff"], 0.0)
        self.assertTrue(res_audit["passed"])

    def test_finite_sample_exchangeability_and_m8_abstention(self):
        # m_eff = 8 MUST abstain (+inf) at delta = 0.10
        bags_8 = {f"P{i}": [float(i + 1), float(i + 2), float(i + 3), float(i + 4), float(i + 5)] for i in range(8)}
        r8 = C19.session_fraction_quantile(bags_8, epsilon=0.20, delta=0.10)
        self.assertTrue(r8["is_infinite"])
        self.assertEqual(r8["effective_groups"], 8)
        self.assertEqual(RC.encode_unbounded(r8["q"]), {RC.UNBOUNDED_TAG_KEY: "+inf"})

        # Monte Carlo exchangeability verification at m_eff = 19, n_i = 10, eps = 0.20, delta = 0.10
        rng = np.random.default_rng(20261205)
        n_trials = 250
        m_cal = 19
        n_q = 10
        passes = 0
        for t_idx in range(n_trials):
            cal_bags = {f"C{i}": rng.exponential(1.0, size=n_q).tolist() for i in range(m_cal)}
            q_cal = C19.session_fraction_quantile(cal_bags, epsilon=0.20, delta=0.10)["q"]
            self.assertTrue(math.isfinite(q_cal))
            test_scores = rng.exponential(1.0, size=n_q)
            if float(np.mean(test_scores <= q_cal)) + 1e-12 >= 0.80:
                passes += 1
        emp_rate = passes / n_trials
        # Theoretical lower bound is 1 - delta = 0.90; allow finite-MC sampling margin
        self.assertGreaterEqual(emp_rate, 0.85)


class EndToEndAndScorerE22(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        write_release(cls.root / "release", n_people=60, seed=42)
        cls.receipt = C22.run(cls.root / "release", cls.root / "out", mounted=False, workers=2)
        cls.out = cls.root / "out"
        cls.receipt_path = cls.out / C22.REPORT

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_e22_bdf_end_to_end_sha256sums_and_score(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r)
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        a = r["E22"]["analysis"]
        self.assertTrue(a["stage_a_query_key_parity"])
        self.assertTrue(a["negative_controls"]["all_passed"])
        self.assertEqual(set(a["arms"].keys()), set(C22.ALL_ARMS))

        text = self.receipt_path.read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertNotIn("P900", text)
        sums_path = self.out / "SHA256SUMS.txt"
        self.assertTrue(sums_path.exists())
        self.assertEqual(S22.verify_sha256sums(sums_path, (C22.REPORT, C22.COVERAGE)), [])

        # Without allow_fixture, synthetic_fixture MUST be refused
        refused = S22.score(r, allow_fixture=False, receipt_path=self.receipt_path)
        self.assertEqual(refused["status"], "refused")
        self.assertIn("mode_not_scorable", refused["problems"])

        scored = S22.score(r, allow_fixture=True, receipt_path=self.receipt_path)
        self.assertEqual(scored["status"], "scored", scored)
        self.assertTrue(scored["sha256sums_verified"])
        self.assertIn(scored["decision"], ("PROVISIONALLY_STRONG_LOCAL_ONLY", "NEGATIVE_RESULT"))

    def test_multiday_day1_day2_bdf_end_to_end_isolation(self):
        """Generate multi-participant Day-1 + Day-2 BDF triplets; verify extraction & strict Day-2 scoping."""
        rel_md = self.root / "release_multiday"
        write_release(rel_md, n_people=40, seed=108)
        extra_rows = []
        for idx in range(4):
            code = f"P{9001 + idx}"
            folder = rel_md / "PREPROCESSED" / code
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

        with (rel_md / "labels_train.csv").open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            orig_rows = list(reader)
        day1_pids = {f"P{9001 + idx}" for idx in range(4)}
        for row in orig_rows:
            if row["participant_id"] in day1_pids:
                d1 = dict(row)
                d1["day"] = "1"
                extra_rows.append(d1)
        with (rel_md / "labels_train.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(orig_rows + extra_rows)

        out_md = self.root / "out_multiday"
        r_md = C22.run(rel_md, out_md, mounted=False, workers=2)
        self.assertEqual(r_md["job_status"], "completed", r_md)
        self.assertEqual(r_md["extraction"]["eye_access_violations"], 0)
        self.assertEqual(r_md["population"]["sessions_by_day"].get("1"), 4)
        self.assertEqual(r_md["population"]["sessions_by_day"].get("2"), 40)
        # Day-2 analysis evaluates exclusively the 40 Day-2 sessions (zero Day-1 sessions evaluated)
        self.assertEqual(r_md["E22"]["analysis"]["sessions"], 40)
        self.assertEqual(r_md["E22"]["analysis"]["queries"], 200)
        self.assertTrue(r_md["E22"]["analysis"]["stage_a_query_key_parity"])
        scored_md = S22.score(r_md, allow_fixture=True, receipt_path=out_md / C22.REPORT)
        self.assertEqual(scored_md["status"], "scored", scored_md)

    def test_adversarial_score_e22_refusals_and_mounted_promotion(self):
        # 1. Bool disguised as int / float
        bad_bool_int = copy.deepcopy(self.receipt)
        bad_bool_int["extraction"]["eye_access_violations"] = False
        res = S22.score(bad_bool_int, allow_fixture=True)
        self.assertEqual(res["status"], "refused")
        self.assertIn("eye_access_violations_not_zero", res["problems"])

        bad_bool_flt = copy.deepcopy(self.receipt)
        bad_bool_flt["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["finite_availability"] = True
        res = S22.score(bad_bool_flt, allow_fixture=True)
        self.assertEqual(res["status"], "refused")

        # 2. NaN & raw Infinity via in-memory AND strict_load_json
        bad_nan = copy.deepcopy(self.receipt)
        bad_nan["E22"]["analysis"]["arms"]["E19_INCUMBENT"]["cov"] = float("nan")
        self.assertEqual(S22.score(bad_nan, allow_fixture=True)["status"], "refused")
        nan_file = self.root / "nan_receipt.json"
        nan_file.write_text('{"x": NaN}', encoding="utf-8")
        with self.assertRaises(ValueError):
            S22.strict_load(nan_file)

        # 3. Missing provenance in organizer_mount mode
        mounted = copy.deepcopy(self.receipt)
        mounted["mode"] = "organizer_mount"
        mounted["cohort_exclusion"] = _fake_mounted_exclusion()
        mounted["E22"]["analysis"]["sessions"] = S22.HISTORICAL_E16_SESSIONS
        mounted["E22"]["analysis"]["queries"] = S22.HISTORICAL_E16_QUERIES
        mounted["E22"]["analysis"]["query_key_sha256"] = S22.HISTORICAL_E16_QUERY_SHA256
        delta_s = S22.HISTORICAL_E16_SESSIONS - self.receipt["E22"]["analysis"]["sessions"]
        delta_q = S22.HISTORICAL_E16_QUERIES - self.receipt["E22"]["analysis"]["queries"]
        mounted["E22"]["analysis"]["fold_commitments"][0]["held_sessions"] += delta_s
        mounted["E22"]["analysis"]["fold_commitments"][0]["held_queries"] += delta_q
        no_prov = S22.score(mounted, allow_fixture=False, provenance_path=None)
        self.assertEqual(no_prov["status"], "refused")
        self.assertIn("missing_external_trusted_provenance", no_prov["problems"])

        # 4. Forged code_sha256 & forged SHA256SUMS.txt
        bad_hash = copy.deepcopy(self.receipt)
        bad_hash["code_sha256"] = "0" * 64
        self.assertIn("provenance_mismatch:code_sha256", S22.score(bad_hash, allow_fixture=True)["problems"])

        sums_dir = self.root / "tamper_sums"
        sums_dir.mkdir(exist_ok=True)
        (sums_dir / C22.REPORT).write_text(self.receipt_path.read_text(encoding="utf-8"), encoding="utf-8")
        (sums_dir / C22.COVERAGE).write_text((self.out / C22.COVERAGE).read_text(encoding="utf-8"), encoding="utf-8")
        bad_sums = sums_dir / "SHA256SUMS.txt"
        bad_sums.write_text(f"{'f' * 64}  {C22.REPORT}\n{'a' * 64}  {C22.COVERAGE}\n", encoding="utf-8")
        res_sums = S22.score(self.receipt, allow_fixture=True, receipt_path=sums_dir / C22.REPORT)
        self.assertEqual(res_sums["status"], "refused")
        self.assertTrue(any(p.startswith("sha256sums:digest_mismatch:") for p in res_sums["problems"]))

        # 5. Uncalibrated +inf bypass (m_eff < 9 with finite threshold OR all-inf with finite_availability > 0)
        bad_inf = copy.deepcopy(self.receipt)
        fc0 = bad_inf["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["fold_cal_records"][0]
        fc0["m_eff"] = 8
        fc0["is_infinite"] = False
        fc0["q_tagged"] = 1.5
        bad_inf["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["cal_effective_participants_by_fold"][0] = 8
        bad_inf["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["min_m_eff"] = 8
        bad_inf["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]["fold_thresholds_tagged"][0] = 1.5
        res_inf = S22.score(bad_inf, allow_fixture=True)
        self.assertEqual(res_inf["status"], "refused")
        self.assertTrue(any("uncalibrated_inf_bypass" in p for p in res_inf["problems"]))

        # 6. Negative-control failures (m8 abstention bypassed & causal perturbation failed)
        bad_nc_m8 = copy.deepcopy(self.receipt)
        bad_nc_m8["E22"]["analysis"]["negative_controls"]["NC_SMALL_M8_ABSTENTION"]["is_infinite"] = False
        bad_nc_m8["E22"]["analysis"]["negative_controls"]["NC_SMALL_M8_ABSTENTION"]["q_tagged"] = 2.0
        bad_nc_m8["E22"]["analysis"]["negative_controls"]["NC_SMALL_M8_ABSTENTION"]["passed"] = False
        res_m8 = S22.score(bad_nc_m8, allow_fixture=True)
        self.assertEqual(res_m8["status"], "refused")
        self.assertIn("negative_control_failure:m8_abstention_bypassed", res_m8["problems"])

        bad_nc_causal = copy.deepcopy(self.receipt)
        bad_nc_causal["E22"]["analysis"]["negative_controls"]["NC_CAUSAL_PERTURBATION"]["live_held_audit"]["pred_max_abs_diff"] = 1e-3
        bad_nc_causal["E22"]["analysis"]["negative_controls"]["NC_CAUSAL_PERTURBATION"]["passed"] = False
        res_causal = S22.score(bad_nc_causal, allow_fixture=True)
        self.assertEqual(res_causal["status"], "refused")
        self.assertIn("negative_control_failure:causal_perturbation", res_causal["problems"])

        # 7. Valid mounted receipt with passing gates + trusted provenance + SHA256SUMS -> PROMOTE_TO_CHAMPION
        promo_dir = self.root / "promo_mount"
        promo_dir.mkdir(exist_ok=True)
        promo = copy.deepcopy(mounted)
        # Construct consistent passing advancement metrics for C1_LAGRANGIAN_TAIL_BOX
        c1 = promo["E22"]["analysis"]["arms"]["C1_LAGRANGIAN_TAIL_BOX"]
        e19 = promo["E22"]["analysis"]["arms"]["E19_INCUMBENT"]
        c1["ci95"] = [0.88, 0.96]
        c1["session_fraction_ge80_rate"] = 0.92
        c1["finite_availability"] = 1.0
        c1["inf_share"] = 0.0
        c1["wid"] = float(e19["wid"]) * 0.70
        c1["isc"] = float(e19["isc"]) * 0.70
        promo["E22"]["analysis"]["arms"]["NC_INVERTED_TAIL_WEIGHTS"]["wid"] = float(e19["wid"]) * 1.40
        promo["E22"]["analysis"]["arms"]["NC_INVERTED_TAIL_WEIGHTS"]["isc"] = float(e19["isc"]) * 1.40
        promo["E22"]["analysis"]["negative_controls"]["NC_INVERTED_TAIL_WEIGHTS"]["c1_strictly_better_on_width_or_isc"] = True
        promo["E22"]["analysis"]["negative_controls"]["NC_INVERTED_TAIL_WEIGHTS"]["passed"] = True
        promo["E22"]["analysis"]["negative_controls"]["all_passed"] = True
        cmp_c1 = promo["E22"]["analysis"]["comparisons_vs_e19"]["C1_LAGRANGIAN_TAIL_BOX"]
        cmp_c2 = promo["E22"]["analysis"]["comparisons_vs_e19"]["C2_ADAPTIVE_TAIL_ASSURED"]
        cmp_c1["width_ratio"] = {"ratio": 0.70, "ci95": [0.65, 0.76], "p_raw": 0.001, "valid_clusters": 60}
        cmp_c1["isc_ratio"] = {"ratio": 0.70, "ci95": [0.65, 0.76], "p_raw": 0.001, "valid_clusters": 60}
        cmp_c1["p_arm_raw"] = 0.002
        cmp_c2["p_arm_raw"] = 0.500
        cmp_c1["p_arm_holm"] = 0.004
        cmp_c2["p_arm_holm"] = 0.500
        cmp_c1["holm_rejected"] = True
        cmp_c2["holm_rejected"] = False
        cmp_c1["advancement_checks"] = {
            "validity_ci_lo_ge_0p85": True,
            "finite_availability_ge_0p70": True,
            "min_m_eff_ge_9": True,
            "worst_modality_parity": True,
            "efficiency_margin_le_0p85": True,
            "holm_significant": True,
            "nc_inverted_beaten": True,
            "passed_all": True,
        }
        promo["E22"]["decisions"] = C22.decide(
            promo["E22"]["analysis"],
            mounted_provenance_verified=False,
            mode="organizer_mount",
        )
        promo_rec_path = promo_dir / C22.REPORT
        promo_rec_path.write_text(json.dumps(promo, indent=2, allow_nan=False), encoding="utf-8")
        (promo_dir / C22.COVERAGE).write_text((self.out / C22.COVERAGE).read_text(encoding="utf-8"), encoding="utf-8")
        sums_ok = _rewrite_sha256sums(promo_dir, C22.REPORT, C22.COVERAGE)
        prov_path = promo_dir / "PROVENANCE_E22.json"
        prov_path.write_text(json.dumps(_make_prov_doc(promo_rec_path, promo), indent=2, allow_nan=False), encoding="utf-8")

        scored_promo = S22.score(
            promo,
            allow_fixture=False,
            provenance_path=prov_path,
            receipt_path=promo_rec_path,
            sha256sums_path=sums_ok,
        )
        self.assertEqual(scored_promo["status"], "scored", scored_promo)
        self.assertEqual(scored_promo["decision"], "PROMOTE_TO_CHAMPION")
        self.assertEqual(scored_promo["selected_arm"], "C1_LAGRANGIAN_TAIL_BOX")
        self.assertTrue(scored_promo["trusted_provenance_verified"])


if __name__ == "__main__":
    unittest.main()
