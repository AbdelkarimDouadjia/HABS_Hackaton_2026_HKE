"""Adversarial Independent Acceptance Suite (PROJECT OMEGA — EMPIRICAL CLOSURE).

Implements Tests A through L, non-AST directional certificate witness, E19 Stage A/C horizon parity,
E20 symmetric LOO null exchangeability, and E20 positive-surrogate refusal check.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from physiotrust import campaign_e16 as C16
from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e20 as C20
from physiotrust import cloud
from physiotrust import e20_surrogate as SURR
from physiotrust import e20_temporal as E20T
from physiotrust import engine as E
from physiotrust import score_e19 as S19
from physiotrust import score_e20 as S20
from physiotrust.design import verdict as V
from physiotrust.interfaces import evidence_planner as EP
from physiotrust.raw import cohort_filter as C
from physiotrust.synthetic import cohort as synthetic_cohort
from physiotrust.synthetic_raw import write_release

warnings.simplefilter("ignore")

ROOT = Path(__file__).resolve().parents[2]
HIST_E8 = Path(r"F:\HABS_Competition_Sprint_2026\physiotrust-e8")
HIST_ATLAS2 = Path(r"F:\HABS_Competition_Sprint_2026\physiotrust-atlas2")


def _fake_mounted_exclusion() -> dict:
    return {
        "policy": C.POLICY_ID,
        "source_metadata_sha256": dict(C.PINNED_TABLES),
        "frozen_protection_proof_passed": True,
        "c1_recorded_codes_excluded": 113,
        "protected_codes_proved_excluded_in_local_audit": 36,
        "eligible_cohorts_after_metadata_filter": ["2", "3"],
    }


def _score_cli(module_name: str, path: Path, allow_fixture: bool = False) -> tuple[int, dict]:
    cmd = [sys.executable, "-B", "-m", module_name, str(path)]
    if allow_fixture:
        cmd.append("--allow-fixture")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    return proc.returncode, json.loads(proc.stdout)


class EmpiricalClosureAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)

        write_release(base / "rel_e19", n_people=30, seed=19)
        cls.e19_receipt = C19.run(base / "rel_e19", base / "out_e19", mounted=False, workers=2)
        cls.e19_path = base / "out_e19" / C19.REPORT

        write_release(base / "rel_e20", n_people=12, seed=71)
        cls.e20_receipt = C20.run(base / "rel_e20", base / "out_e20", mounted=False, workers=2, n_surrogates=9)
        cls.e20_path = base / "out_e20" / C20.REPORT

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------------ Test A
    def test_A_production_scorers_reject_synthetic_without_flag(self):
        rc19, d19 = _score_cli("physiotrust.score_e19", self.e19_path, allow_fixture=False)
        self.assertEqual(rc19, 1)
        self.assertEqual(d19["status"], "refused")
        self.assertIn("mode_not_scorable", d19["problems"])

        rc20, d20 = _score_cli("physiotrust.score_e20", self.e20_path, allow_fixture=False)
        self.assertEqual(rc20, 1)
        self.assertEqual(d20["status"], "refused")
        self.assertIn("mode_not_scorable", d20["problems"])

        rc19_ok, d19_ok = _score_cli("physiotrust.score_e19", self.e19_path, allow_fixture=True)
        self.assertEqual(rc19_ok, 0)
        self.assertEqual(d19_ok["status"], "scored")

        rc20_ok, d20_ok = _score_cli("physiotrust.score_e20", self.e20_path, allow_fixture=True)
        self.assertEqual(rc20_ok, 0)
        self.assertEqual(d20_ok["status"], "scored")

    # ------------------------------------------------------------------ Test B
    def test_B_fixture_flags_and_relabels_cannot_promote_ledger(self):
        ledger = EP.campaign_status_ledger(e19_receipt=self.e19_path, e20_receipt=self.e20_path)
        self.assertEqual(ledger["E19"]["evidence_class"], "Synthetic")
        self.assertEqual(ledger["E20"]["evidence_class"], "Synthetic")
        self.assertNotEqual(ledger["E19"]["evidence_class"], "Empirically validated")
        self.assertNotEqual(ledger["E20"]["evidence_class"], "Empirically validated")

        with tempfile.TemporaryDirectory() as td:
            f19 = Path(td) / "relabel_e19.json"
            p19 = copy.deepcopy(self.e19_receipt)
            p19["mode"] = "organizer_mount"
            f19.write_text(json.dumps(p19, allow_nan=False), encoding="utf-8")

            f20 = Path(td) / "relabel_e20.json"
            p20 = copy.deepcopy(self.e20_receipt)
            p20["mode"] = "organizer_mount"
            f20.write_text(json.dumps(p20, allow_nan=False), encoding="utf-8")

            tampered_ledger = EP.campaign_status_ledger(e19_receipt=f19, e20_receipt=f20)
            self.assertEqual(tampered_ledger["E19"]["evidence_class"], "Blocked")
            self.assertEqual(tampered_ledger["E20"]["evidence_class"], "Blocked")

    # ------------------------------------------------------------------ Test C
    def test_C_mounted_e20_forbids_threshold_override_and_blocks_stage0(self):
        rel_dir = Path(self.tmp.name) / "rel_e20"
        with tempfile.TemporaryDirectory() as td, patch.object(C20.cloud, "MOUNT", rel_dir), patch.object(
            C20.C, "mounted_exclusions", return_value=(frozenset(), _fake_mounted_exclusion())
        ), patch.object(C20.F, "run_extraction", side_effect=AssertionError("must not extract after Stage 0 reject")) as ext:
            with self.assertRaises(ValueError):
                C20.run(rel_dir, Path(td) / "override", mounted=True, min_participants=8, min_videos=8)
            self.assertFalse(ext.called)

            with self.assertRaises(RuntimeError):
                C20.process(rel_dir, Path(td) / "default")
            self.assertFalse(ext.called)
            r = json.loads((Path(td) / "default" / C20.REPORT).read_text(encoding="utf-8"))
            self.assertEqual(r["job_status"], "stage0_rejected")
            self.assertEqual(r["E20"]["status"], "rejected_before_outcomes")

    # ------------------------------------------------------------------ Test D
    def test_D_missing_files_and_broken_receipts_fail_closed(self):
        missing = Path(self.tmp.name) / "nonexistent_receipt.json"
        rc19, d19 = _score_cli("physiotrust.score_e19", missing, allow_fixture=False)
        self.assertEqual(rc19, 1)
        self.assertEqual(d19["status"], "refused")

        rc20, d20 = _score_cli("physiotrust.score_e20", missing, allow_fixture=False)
        self.assertEqual(rc20, 1)
        self.assertEqual(d20["status"], "refused")

        # Codex test_receipt_refusal check: failed stage + sessions=0 + impossible intersection
        bad19 = copy.deepcopy(self.e19_receipt)
        bad19["stages"] = {"E19_assurance": {"status": "failed"}}
        bad19["E19"]["analysis"]["sessions"] = 0
        bad19["E19"]["analysis"]["Stage_E_usable_assurance"]["useful_and_covered_rate"] = 0.99
        bad19["E19"]["analysis"]["Stage_E_usable_assurance"]["finite_interval_availability"] = 0.50
        res19 = S19.score(bad19, allow_fixture=True)
        self.assertEqual(res19["status"], "refused")
        self.assertIn("E19_assurance_stage_not_computed", res19["problems"])
        self.assertIn("sessions_must_be_positive", res19["problems"])
        self.assertIn("impossible_intersection:useful_and_covered_gt_finite_availability", res19["problems"])

    # ------------------------------------------------------------------ Test E
    def test_E_wrong_protocol_hash_fails_closed(self):
        b19 = copy.deepcopy(self.e19_receipt)
        b19["protocol_lf_sha256"] = "0" * 64
        s19 = S19.score(b19, allow_fixture=True)
        self.assertEqual(s19["status"], "refused")
        self.assertIn("provenance_mismatch:protocol_lf_sha256", s19["problems"])

        b20 = copy.deepcopy(self.e20_receipt)
        b20["protocol_lf_sha256"] = "0" * 64
        s20 = S20.score(b20, allow_fixture=True)
        self.assertEqual(s20["status"], "refused")
        self.assertIn("provenance_mismatch:protocol_lf_sha256", s20["problems"])

    # ------------------------------------------------------------------ Test F
    def test_F_wrong_code_sha256_fails_closed(self):
        b19 = copy.deepcopy(self.e19_receipt)
        b19["code_sha256"] = "f" * 64
        s19 = S19.score(b19, allow_fixture=True)
        self.assertEqual(s19["status"], "refused")
        self.assertIn("provenance_mismatch:code_sha256", s19["problems"])

        b20 = copy.deepcopy(self.e20_receipt)
        b20["code_sha256"] = "f" * 64
        s20 = S20.score(b20, allow_fixture=True)
        self.assertEqual(s20["status"], "refused")
        self.assertIn("provenance_mismatch:code_sha256", s20["problems"])

    # ------------------------------------------------------------------ Test G
    def test_G_altered_target_masks_fail_closed(self):
        b19 = copy.deepcopy(self.e19_receipt)
        b19["E19"]["analysis"]["Stage_B_hcp"]["evaluated_targets"] = list(E.TARGETS[:-1])
        s19 = S19.score(b19, allow_fixture=True)
        self.assertEqual(s19["status"], "refused")
        self.assertIn("altered_target_mask", s19["problems"])

        b20 = copy.deepcopy(self.e20_receipt)
        del b20["E20"]["analysis"]["primary_person_disjoint_5fold"]["arm_mean_concordance"]["T3_SURR"]
        s20 = S20.score(b20, allow_fixture=True)
        self.assertEqual(s20["status"], "refused")
        self.assertIn("altered_target_or_arm_mask", s20["problems"])

        b20_avg = copy.deepcopy(self.e20_receipt)
        b20_avg["E20"]["analysis"]["repeated_exposure_audit"]["silent_averaging_performed"] = True
        s20_avg = S20.score(b20_avg, allow_fixture=True)
        self.assertEqual(s20_avg["status"], "refused")
        self.assertIn("altered_target_or_arm_mask", s20_avg["problems"])

    # ------------------------------------------------------------------ Test H
    def test_H_unauthorized_population_membership_fails_closed(self):
        # Craft organizer_mount claims with corrupted cohort_exclusion or cohort "1" present
        for name, base_rec, scorer in (("E19", self.e19_receipt, S19), ("E20", self.e20_receipt, S20)):
            m1 = copy.deepcopy(base_rec)
            m1["mode"] = "organizer_mount"
            m1["cohort_exclusion"] = {"fixture": True}
            r1 = scorer.score(m1, allow_fixture=False)
            self.assertEqual(r1["status"], "refused", name)
            self.assertIn("unauthorized_population_or_missing_cohort_exclusion_proof", r1["problems"], name)

            m2 = copy.deepcopy(base_rec)
            m2["mode"] = "organizer_mount"
            ce2 = _fake_mounted_exclusion()
            ce2["eligible_cohorts_after_metadata_filter"] = ["1", "2"]
            m2["cohort_exclusion"] = ce2
            r2 = scorer.score(m2, allow_fixture=False)
            self.assertEqual(r2["status"], "refused", name)
            self.assertIn("unauthorized_population_or_missing_cohort_exclusion_proof", r2["problems"], name)

    # ------------------------------------------------------------------ Test I
    def test_I_protected_cohort1_excluded_before_outcome_access(self):
        with tempfile.TemporaryDirectory() as td:
            rel_c1 = Path(td) / "rel_c1"
            write_release(rel_c1, n_people=10, seed=123)
            # Mark first participant rows as Cohort "1" in labels_train.csv
            l_csv = rel_c1 / "labels_train.csv"
            df_l = pd.read_csv(l_csv)
            c1_pid = str(df_l["participant_id"].iloc[0])
            df_l.loc[df_l["participant_id"] == c1_pid, "cohort"] = 1
            df_l.to_csv(l_csv, index=False)

            with patch.object(C19.F, "run_extraction", side_effect=AssertionError("Cohort 1 reached extraction!")) as ext19:
                with self.assertRaises(ValueError):
                    C19.run(rel_c1, Path(td) / "out19", mounted=False, workers=1)
                self.assertFalse(ext19.called)

            with patch.object(C20.F, "run_extraction", side_effect=AssertionError("Cohort 1 reached extraction!")) as ext20:
                with self.assertRaises(ValueError):
                    C20.run(rel_c1, Path(td) / "out20", mounted=False, workers=1)
                self.assertFalse(ext20.called)

            # And when `mounted` exclusion list blocks c1_pid in X.inventory, zero Cohort 1 trials appear in inventory
            recs, released, _ = C20.X.inventory(rel_c1, frozenset({c1_pid}), prospective=True)
            self.assertTrue(all(str(r.trials[0]["cohort"]) != "1" for r in recs))
            self.assertEqual(released["available_recordings"], len(recs))

    # ------------------------------------------------------------------ Test J
    def test_J_repeated_sessions_and_exposures_do_not_inflate_n(self):
        # E19 participant-level deduplication: 8 PIDs x 10 scores -> dedup_participants=8, must abstain (+inf)
        bags = {f"subj_{i:02d}": [0.3 + 0.05 * i] * 10 for i in range(8)}
        sf = C19.session_fraction_quantile(bags, epsilon=0.20, delta=0.10)
        self.assertEqual(sf["dedup_participants"], 8)
        self.assertEqual(sf["effective_groups"], 8)
        self.assertTrue(sf["is_infinite"])

        # E20 repeated exposure policy: duplicate (pid, video) with exposure=2 excluded without silent averaging
        rel_dir = Path(self.tmp.name) / "rel_e20"
        recs, _, _ = C20.X.inventory(rel_dir, frozenset(), prospective=False)
        cfg = C20.cloud.config()
        trials, _, _, _ = C20.F.run_extraction(recs, cfg, 2, 1e18, E20T.extract_recording_e20, lambda *_: None)
        dup_trials = list(trials)
        extra = copy.deepcopy(trials[0])
        extra["exposure"] = 2
        extra["rating_arousal"] = 8.99
        dup_trials.append(extra)
        res = E20T.evaluate_e20_ladder(dup_trials, n_folds=5, n_surrogates=9, seed=20261204)
        self.assertEqual(res["repeated_exposure_policy"], "first_exposure_only")
        audit = res["repeated_exposure_audit"]
        self.assertFalse(audit["silent_averaging_performed"])
        self.assertGreaterEqual(audit["repeated_exposures_excluded"], 1)
        self.assertEqual(audit["trials_retained"], audit["unique_pid_video_cells"])

    # ------------------------------------------------------------------ Test K
    def test_K_canonical_engine_prediction_bit_exact_parity(self):
        # Build deterministic training cohort & JSON inference request
        train_df = synthetic_cohort(n_people=24, clips=16, seed=2026)
        train_df["cohort"] = "2"
        support_clips = [
            {
                "video": f"V_S_{k}",
                "theme": "calm",
                "category": "neutral",
                "order": k + 1,
                "start_s": float(k * 20),
                "end_s": float(k * 20 + 15),
                "duration": 15.0,
                "exposure": 1,
                "observed": {"clean_0_1_relative": 0.12 * (k - 2), "heart_rate_change": -0.05 * k},
            }
            for k in range(5)
        ]
        query_clips = [
            {
                "video": f"V_Q_{m}",
                "theme": "calm",
                "category": "neutral",
                "order": 11 + m,
                "start_s": float(200 + m * 20),
                "end_s": float(215 + m * 20),
                "duration": 15.0,
                "exposure": 1,
            }
            for m in range(2)
        ]
        request = {"cohort": "2", "day": 2, "budget": 5, "support": support_clips, "queries": query_clips}

        eng_now = E.Engine()
        eng_now.fit(train_df)
        out_now = eng_now.predict(request)

        # Compare predictions bit-for-bit against historical baseline worktree(s)
        checked_refs = 0
        for ref_name, ref_dir in (("a03e78d", HIST_E8), ("4fa8b9d", HIST_ATLAS2)):
            if not (ref_dir / "physiotrust" / "engine.py").is_file():
                continue
            checked_refs += 1
            script = (
                "import json, sys; sys.path.insert(0, r'" + str(ref_dir) + "'); "
                "from physiotrust.synthetic import cohort; from physiotrust.engine import Engine; "
                "df = cohort(n_people=24, clips=16, seed=2026); df['cohort'] = '2'; "
                "e = Engine(); e.fit(df); "
                "req = json.loads(sys.stdin.read()); "
                "print(json.dumps(e.predict(req), sort_keys=True))"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                input=json.dumps(request),
                cwd=str(ref_dir),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_ref = json.loads(proc.stdout)
            self.assertEqual(out_now["queries"], out_ref["queries"], f"Query predictions/intervals mismatch vs {ref_name}")
            self.assertEqual(out_now["reliability"], out_ref["reliability"], f"Reliability mismatch vs {ref_name}")
            self.assertEqual(out_now["assurance"], out_ref["assurance"], f"Assurance mismatch vs {ref_name}")
            # Also verify core engine & capabilities SHA-256 unchanged
            self.assertEqual(
                (ROOT / "physiotrust" / "engine.py").read_bytes().replace(b"\r\n", b"\n"),
                (ref_dir / "physiotrust" / "engine.py").read_bytes().replace(b"\r\n", b"\n"),
            )
            self.assertEqual(
                (ROOT / "physiotrust" / "capabilities.json").read_bytes().replace(b"\r\n", b"\n"),
                (ref_dir / "physiotrust" / "capabilities.json").read_bytes().replace(b"\r\n", b"\n"),
            )
        self.assertGreaterEqual(checked_refs, 1)

    # ------------------------------------------------------------------ Test L
    def test_L_process_py_dispatch_route_and_rollback(self):
        canon_proc = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", "a03e78d179fd71641495a6a1e814087e0bbce32e:process.py"]
        )
        head_proc = subprocess.check_output(["git", "-C", str(ROOT), "show", "HEAD:process.py"])
        self.assertEqual(head_proc, canon_proc)

        for camp, mod in (("e19", C19), ("e20", C20)):
            patch_path = ROOT / "dispatch" / f"route_{camp}.patch"
            self.assertTrue(patch_path.is_file())
            with tempfile.TemporaryDirectory() as td:
                env = {**os.environ, "GIT_INDEX_FILE": str(Path(td) / "index")}
                subprocess.check_call(["git", "-C", str(ROOT), "read-tree", "HEAD"], env=env)
                subprocess.check_call(["git", "-C", str(ROOT), "apply", "--cached", str(patch_path)], env=env)
                routed_src = subprocess.check_output(["git", "-C", str(ROOT), "show", ":process.py"], env=env).decode("utf-8")

                ns_routed = {"__file__": str(ROOT / "process.py")}
                exec(compile(routed_src, "process.py", "exec"), ns_routed)
                with patch.object(Path, "resolve", return_value=Path("/data")), patch.object(mod, "process") as target:
                    ns_routed["process"](Path("/data"), Path("unused_out"))
                    target.assert_called_once_with(Path("/data"), Path("unused_out"))

                subprocess.check_call(
                    ["git", "-C", str(ROOT), "apply", "--cached", "--reverse", str(patch_path)], env=env
                )
                restored_tree = subprocess.check_output(["git", "-C", str(ROOT), "write-tree"], env=env).strip()
                head_tree = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD^{tree}"], env=env).strip()
                self.assertEqual(restored_tree, head_tree)
                restored_src = subprocess.check_output(["git", "-C", str(ROOT), "show", ":process.py"], env=env).decode("utf-8")
                ns_fallback = {"__file__": str(ROOT / "process.py")}
                exec(compile(restored_src, "process.py", "exec"), ns_fallback)
                with patch.object(Path, "resolve", return_value=Path("/data")), patch.object(cloud, "process") as fb_target:
                    ns_fallback["process"](Path("/data"), Path("unused_out"))
                    fb_target.assert_called_once_with(Path("/data"), Path("unused_out"))

    # ------------------------------------------------------------------ Witnesses
    def test_witness_non_ast_directional_certificate_real_dataframe(self):
        # Construct an imbalanced heteroscedastic real DataFrame with sufficient N so both LS & IRLS > 0 and differ cleanly
        rng = np.random.default_rng(20261204)
        rows = []
        vids = [f"v_{k:02d}" for k in range(12)]
        themes = ["T1" if k < 6 else "T2" for k in range(12)]
        true_mu = np.array([1.5, 1.8, 2.0, 8.0, 8.2, 8.5, 1.5, 1.8, 2.0, 8.0, 8.2, 8.5])
        for p in range(160):
            pid = f"part_{p:03d}"
            p_off = float(rng.normal(0.0, 0.25))
            # Unbalanced degree: half participants rate 10 clips, half rate 2 clips
            chosen = rng.choice(12, size=(10 if p % 2 == 0 else 2), replace=False)
            for idx in chosen:
                r = float(np.clip(true_mu[idx] + p_off + rng.normal(0.0, 0.15), 1.0, 9.0))
                rows.append({"pid": pid, "video": vids[idx], "video_theme": themes[idx], "rating_arousal": r})
        df = pd.DataFrame(rows)

        cert = V.directional_certificate(df, n=8, alpha=0.05)
        ls_lb = cert["least_squares"]["lower_info_bound"]
        irls_lb = cert["irls_optimized"]["lower_info_bound"]
        self.assertGreater(irls_lb, 0.0, cert)
        self.assertGreater(abs(ls_lb - irls_lb), 1e-2, cert)
        self.assertGreater(cert["radius_reduction"], 0.0)

        ep_rec = EP.design_certificate(df, n=8, alpha=0.05)
        self.assertAlmostEqual(ep_rec["quantities"]["lower_info_bound"], irls_lb, places=12)
        self.assertAlmostEqual(ep_rec["quantities"]["certified_lower_info_bound"], irls_lb, places=12)

    def test_witness_e19_stage_a_and_stage_c_horizon_parity(self):
        frame = synthetic_cohort(n_people=16, clips=18, seed=19)
        frame["cohort"] = "2"
        eligible = frame.order.gt(10) & frame[E.TARGETS].notna().any(axis=1)
        expected_late_count = int(eligible.sum())
        self.assertGreater(expected_late_count, 0)
        actual = C19.analyse(frame)
        hist = C16.ri._finite(C16.analyse(frame))
        self.assertEqual(actual["Stage_A_parity"], hist)
        self.assertEqual(actual["Stage_C_causal_budget"]["common_late_queries_evaluated"], expected_late_count)

    def test_witness_e20_symmetric_loo_and_positive_surrogate_rejection(self):
        rng = np.random.default_rng(20261204)
        P = np.array([[0.1, 0.4, 0.3, 0.2], [0.2, 0.1, 0.5, 0.2], [0.3, 0.2, 0.1, 0.4], [0.4, 0.3, 0.2, 0.1]])
        z_obs, z_surr = [], []
        for k in range(30):
            s = [int(rng.integers(0, 4))]
            for _ in range(179):
                s.append(int(rng.choice(4, p=P[s[-1]])))
            r = SURR.whittle_standardized_jump_cmi([s], n_states=4, n_surrogates=19, seed=100 + k)
            self.assertEqual(r["standardization_policy"], "symmetric_leave_one_out_pool_B_plus_1")
            z_obs.append(r["z_score"])
            z_surr.append(r["one_surrogate_z_score"])
        self.assertLess(abs(float(np.mean(z_obs))), 0.6)
        self.assertLess(abs(float(np.mean(z_surr))), 0.6)

        # Positive surrogate control must fail closed rather than certify T3
        changed = copy.deepcopy(self.e20_receipt)
        cnode = changed["E20"]["analysis"]["primary_person_disjoint_5fold"]["contrasts"]
        cnode["T3_minus_T2"].update(mean=0.06, ci95=[0.05, 0.07])
        cnode["T3_SURR_minus_T2"].update(mean=0.03, ci95=[0.02, 0.04])
        cnode["paired_real_minus_surr_differential"].update(mean=0.03, ci95=[0.02, 0.04])
        dec = C20.decide(changed["E20"]["analysis"])
        self.assertEqual(dec["primary_e20_status"], "surrogate_control_failed_positive")
        self.assertFalse(dec["surr_null_passed"])

    def test_witness_e19_joint_max_preserves_pos_inf_and_k5_slot_invariance(self):
        # Probe Q: +inf in any coordinate must yield +inf in Stage D joint max-score (while all-NaN -> NaN)
        arr = np.array([[np.inf, 1.0], [2.0, np.nan], [np.nan, np.nan]])
        got = C19.joint_max_score(arr, np.ones(2), np.ones(2))
        self.assertEqual(got[0], math.inf)
        self.assertAlmostEqual(got[1], 2.0)
        self.assertTrue(math.isnan(got[2]))

        # Probe A invariant: perturbing late support slots 6..10 must NEVER change Stage C FIXED_K5
        f1 = synthetic_cohort(n_people=16, clips=18, seed=19)
        f1["cohort"] = "2"
        f2 = f1.copy()
        late_sup = (f2["order"] > 5) & (f2["order"] <= 10)
        f2.loc[late_sup, E.TARGETS] = f2.loc[late_sup, E.TARGETS].to_numpy() * 3.0 + 1.5
        a1 = C19.analyse(f1)
        a2 = C19.analyse(f2)
        self.assertEqual(a1["Stage_C_causal_budget"]["horizon_key_sha256"], a1["query_key_sha256"])
        self.assertEqual(a1["Stage_C_causal_budget"]["horizon_key_sha256"], a2["Stage_C_causal_budget"]["horizon_key_sha256"])
        self.assertEqual(a1["Stage_C_causal_budget"]["policies"]["FIXED_K5"], a2["Stage_C_causal_budget"]["policies"]["FIXED_K5"])

    def test_witness_strict_json_partial_extraction_and_stage_e_intersection(self):
        # Probe R19 / F / R20: duplicate keys, 1e9999 float overflow, and partial extraction must fail closed
        for mod_name, rec in (("physiotrust.score_e19", self.e19_receipt), ("physiotrust.score_e20", self.e20_receipt)):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                dup = p / "dup.json"
                dup.write_text('{"mode":"synthetic_fixture",' + json.dumps(rec, allow_nan=False)[1:], encoding="utf-8")
                rc_dup, d_dup = _score_cli(mod_name, dup, allow_fixture=True)
                self.assertEqual(rc_dup, 1)
                self.assertEqual(d_dup["status"], "refused")

                ovf = p / "overflow.json"
                ovf.write_text('{"extra":1e9999,' + json.dumps(rec, allow_nan=False)[1:], encoding="utf-8")
                rc_ovf, d_ovf = _score_cli(mod_name, ovf, allow_fixture=True)
                self.assertEqual(rc_ovf, 1)
                self.assertEqual(d_ovf["status"], "refused")

                part = copy.deepcopy(rec)
                part["extraction"]["counts"]["unattempted_recordings"] = 1
                part_p = p / "partial.json"
                part_p.write_text(json.dumps(part, allow_nan=False), encoding="utf-8")
                rc_part, d_part = _score_cli(mod_name, part_p, allow_fixture=True)
                self.assertEqual(rc_part, 1)
                self.assertEqual(d_part["status"], "refused")
                self.assertIn("incomplete_extraction", d_part["problems"])

        # Probe U: verify direct intersection accounting fields exist and agree with rate
        se = self.e19_receipt["E19"]["analysis"]["Stage_E_usable_assurance"]
        self.assertGreater(se["useful_and_covered_denominator"], 0)
        self.assertLessEqual(se["useful_and_covered_numerator"], se["finite_queries_numerator"])
        self.assertLessEqual(se["finite_queries_numerator"], se["useful_and_covered_denominator"])
        self.assertAlmostEqual(
            se["useful_and_covered_rate"],
            se["useful_and_covered_numerator"] / se["useful_and_covered_denominator"],
            places=9,
        )

    def test_witness_e20_metadata_only_pre_stage0_and_empty_cli_exit_1(self):
        # Verify E20 Stage-0 parses zero numeric ratings on MaskedTokenOnly wrapper and empty CLI exits 1
        import csv

        class _MaskOnly(str):
            def __float__(self):
                raise AssertionError("Parsed numeric rating before Stage 0")

        class _Row(dict):
            def __getitem__(self, k):
                if k in {"rating_arousal", "rating_valence"}:
                    return _MaskOnly(super().__getitem__(k))
                return super().__getitem__(k)

        orig_reader = csv.DictReader

        def _wrap(handle):
            rows = orig_reader(handle)
            return (_Row(r) for r in rows) if Path(handle.name).name == "labels_train.csv" else rows

        rel20 = Path(self.tmp.name) / "rel_e20"
        with tempfile.TemporaryDirectory() as td, patch.object(csv, "DictReader", _wrap):
            r = C20.run(rel20, Path(td) / "out_meta", mounted=False, min_participants=150, min_videos=200)
            self.assertEqual(r["job_status"], "stage0_rejected")


if __name__ == "__main__":
    unittest.main()
