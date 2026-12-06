# Claim-to-Evidence Matrix — PhysioTrust Neon (E25-B / CHALLENGER_B)

Every numerical claim in `PAPER_PHYSIOTRUST_NEON.pdf`, `PRESENTATION_PHYSIOTRUST_NEON.pptx`, `DEMO/index.html`, and the release dossier maps directly to a verified artifact on branch `research/arena-neon-20261205` (Revision 1 release assets rendered at `CODE_E25B_SHA = e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6`, `DOCS_E25B_SHA = 819426cfa77930621f63483905997517468c8bc3`, `FINAL_SINGULARITY_SHA = e82615dfe5a74eef0cc7abac2bb9c99eb9ca5c17`; Pre-Mounted Revision 2 UAC candidate synced in `CANDIDATE_MANIFEST.json` / `RESULTS.json` at `CODE_E25B_R2_SHA = 983baa202e61bc25ee8db285bd15231fc97923d2`, `DOCS_E25B_R2_SHA = 3585fd7a4466a27c065b1caafa8da55acbf082b8`, `MANIFEST_SYNC_SHA = 13be91115a0c3777c67b8c1f1371d73bcf8817af`, `code_manifest_sha256 = 5ca33344f743a96affd5554768256b4f65c0fee3ae91db217b0f50fb90ab9c8f`, `protocol_lf_sha256 = 083c828d5af256eb81db0c7367b3e6fe763a947c00cf5f70a3bdf7a74f307d4d`, `score_e25b/2`, `PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")`, `PZ-1/2/3`, and `physiotrust/experiment_designer_api.py`).

---

## 1. Evidence Class Taxonomy (Zero Conflation)

| Evidence Class | Label in Release | Source Artifacts | What It Proves / Does NOT Prove |
|---|---|---|---|
| **Mounted HABS Prior Baseline** | `Empirically validated` | `RESULTS.json` (`mounted_e19_e20_baseline_reference`, `incumbent_e19_mounted_reference`), Workflows `47458157945` & `47460183328` | Real HABS non-C1 performance for E19 (`109` sessions) & E20 (`203` PIDs). Does **not** validate E22-B or E25-B on mounted data. |
| **Local Synthetic 60+6 BDF E2E** | `PROVISIONALLY_STRONG_LOCAL_ONLY` | `RESULTS.json` (`local_e25b_60bdf`, `milp_frontier_sweep`), `physiotrust/campaign_e25b.py`, `physiotrust/score_e25b.py` | Verifies E25-B pipeline, P0-A..H witnesses, Holm winner `E25B_SIMPLE_QUANTILE_CAPPED`, and fail-closed scorer. Zero empirical HABS weight. |
| **Intact Fallback & Preserved Negative** | `FALLBACK JOB A` / `NEGATIVE_RESULT` | `E22B_P0_AUDIT.md` (`840b5b6f`), `local_e23b_bdf_e2e` (`b5b25cca`), `PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf` (`53737fca`) | E22-B clean on `P0-F = 0.0` & `P0-D`; E23-B preserved as negative (`75%` `w_max` refusal); E24-B superseded by E25-B. |
| **Pending Mounted Dispatch** | `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER` | `DISPATCH_MANIFEST.json`, `dispatch/DISPATCH_E25B.json`, `dispatch/DISPATCH_E22B.json` | Confirms `0` collisions on `origin/main` (`da196ccc`) and exact `GIT_INDEX_FILE` rollback; awaits dispatch owner. |

---

## 2. Claim-by-Claim Provenance Table

| Claim ID | Exact Claim Stated in Release | Primary Source Path & Key | Verified Value / Witness |
|---|---|---|---|
| **C-01** | Mounted E19 established baseline session assurance (pure aggregate) | `research/challenger_neon/RESULTS.json` -> `mounted_e19_e20_baseline_reference.E19` | Workflow `47458157945`, `109` sessions, `4,195` queries, `ge80 = 0.9083` (`[0.8532, 0.9541]`), `worst_mod = 0.9409`, `wid = 10.08`, folds `[29, 27, 30, 26]`, `pac_certified = False` |
| **C-02** | Mounted E20 excluded practical neural concordance gain | `research/challenger_neon/RESULTS.json` -> `mounted_e19_e20_baseline_reference.E20` | Workflow `47460183328`, `203` PIDs, `252` videos, `T3 - T2 = +0.00015` (`[-0.00469, +0.00650]`) |
| **C-03** | `E25B_SIMPLE_QUANTILE_CAPPED` wins 60+6 BDF `M=2` Holm family | `RESULTS.json` -> `local_e25b_60bdf.E25B.analysis.comparisons_vs_e19` | `wid = 3,621.73` vs `E19` `150,237.96` (`width_ratio = 0.02411`, `[0.01968, 0.03044]`, `p_holm = 0.001998`), `useful_ge80 = 0.9167 [0.8500, 0.9833]`, `finite_avail = 1.0000`, `worst_mod = 0.9567` |
| **C-04** | `E25B_MILP_CAPPED_NESTED` rejected honestly by `P0-E` | `RESULTS.json` -> `local_e25b_60bdf.E25B.analysis` & `MILP_FEASIBILITY_FRONTIER.md` | `wid = 2,553.73` (`0.01700x`), `99.90%` EEG share starving `EDA=4.63`, `Resp=3.85`, dropping `useful_ge80 = 0.8667 [0.7667, 0.9333]` (`CI LB 0.7667 < 0.85`) |
| **C-05** | Exact HiGHS MILP frontier `W*(B)` across 6 allocators (`n=18`) | `RESULTS.json` -> `milp_frontier_sweep.frontier` | `W* = 4.122..5.390`: `MILP_OPT` `9–18/18` (`13` at `B=14` post-clamp), `SIMPLE_QUANTILE` `1–14/18`, `LAGRANGIAN` `2–13/18`, `EQUAL_MOD` `0–5/18` |
| **C-06** | Exact `[min(k, F_all) - 1{F_all == 1}]/(m+1)` LOO theorem (`P0-C`) | `THEOREM_SINGULARITY_CAPPED_ASSURANCE.md`, `RESULTS.json` -> `p0_a_to_h_witnesses.p0_abc` | `exhaustive_loo_theorem_check(m=11, k=11)` passes `12/12` `F_all` regimes across `4,096` configs (`F_all=1`: `0/144 = 0.0`) |
| **C-07** | Zero outer-CAL leakage in `E25-B` (`P0-F`) & `E22-B` audit | `REFEREE_P0_A_TO_H_WITNESSES.md`, `E22B_P0_AUDIT.md`, `RESULTS.json` | `CAL*50+100`: `E24-B` drifted `6.0799`, `E25-B` `max_abs_diff = 0.0`, `E22-B` `0.0` (`PASS_EXACT_0.0`) |
| **C-08** | Fixed-declared-denominator budget (`P0-G`) & missingness (`P0-D`) | `RESULTS.json` -> `p0_a_to_h_witnesses.p0_d`, `p0_g` | `P0-D`: `EXCLUDED_EMPTY_REQ` / `EXCLUDED_ALL_MISSING` / `MEASUREMENT_INVALID_INF`; `P0-G` `[1,9]` at `W=4.0`: `declared_wid = 0.8000 <= 4.0` |
| **C-09** | `10`-State Evidence Engine & PAC `22/29/36` separation (`P0-H`) | `physiotrust/evidence_engine_e25b.py`, `RESULTS.json` -> `evidence_engine_e25b` | `10/10` states covered; `PAC_RISK_CERTIFIED` refused on cross-fit `[29, 27, 30, 26]` & bootstrap CIs |
| **C-10** | Local CPU compute latency (`J=10`, excluding raw BDF decode) | `LATENCY_BENCHMARK.md`, `LATENCY_BENCHMARK.json` | Conformal/gating `3..8`: `0.447 ms` median (`0.533 ms` p95); 8-comp sum `343.287 ms`; offline MILP `167.929 ms`; `C2` `4.99..84.87 ms` |
| **C-11** | Section 22/23/27 prior art, `T04` correction, `T07` re-ID rejection & ledger | `COMPETITOR_AND_LITERATURE_TRANSFER.md`, `DISPATCH_APPROVAL_E25B.md` | `T04` = `firdaouseloua/neurohackathon-2026` (`a57e6b57`); `T07` (`f047cdfd`) re-ID rejected; `T24` (`6bcfe884`); `2.3 / 40.0` GPUh (`27` workflows) |
