# Claim-to-Evidence Matrix — PhysioTrust Neon (E24-B / CHALLENGER_B)

Every numerical claim in `PAPER_PHYSIOTRUST_NEON.pdf`, `PRESENTATION_PHYSIOTRUST_NEON.pptx`, `DEMO/index.html`, and the release dossier maps directly to a verified artifact on branch `research/arena-neon-20261205` (`CODE_E24B_SHA = 53737fcae09b736747c37df9fe64546027060953`, `DOCS_E24B_SHA = a526e56e6511db8fde4f8dfff2ee4eac80cec0d2`).

---

## 1. Evidence Class Taxonomy (Zero Conflation)

| Evidence Class | Label in Release | Source Artifacts | What It Proves / Does NOT Prove |
|---|---|---|---|
| **Mounted HABS Prior Baseline** | `Empirically validated` | `RESULTS.json` (`mounted_e19_e20_baseline_reference`, `incumbent_e19_mounted_reference`), Workflows `47458157945` (E19) & `47460183328` (E20) | Real HABS non-Cohort-1 performance for E19 (`109` sessions) & E20 (`203` PIDs). Does **not** validate E22-B or E24-B on mounted data. |
| **Local Synthetic 60+6 BDF E2E** | `PROVISIONALLY_STRONG_LOCAL_ONLY` | `RESULTS.json` (`local_e24b_bdf_e2e`, `local_e22b_bdf_e2e`), `physiotrust/campaign_e24b.py`, `physiotrust/score_e24b.py` | Verifies E24-B/E22-B pipeline, causal gates, P0 `6.1`–`6.7` fixes, Holm family, and fail-closed scorer. Zero empirical mounted HABS weight. |
| **Historical Honest Negative** | `NEGATIVE_RESULT` (`SUPERSEDED`) | `RESULTS.json` (`local_e23b_bdf_e2e`), `CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc` | Proves post-hoc `w_max` refusal caused `75%` infeasibility (`useful=0.2000`) and `E23B_FIT_SELECTOR` missed `0.85` CI LB (`0.8167`). |
| **Pending Mounted Dispatch** | `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER` | `DISPATCH_MANIFEST.json`, `dispatch/DISPATCH_E24B.json`, `dispatch/DISPATCH_E22B.json` | Confirms `0` collisions on `origin/main` (`327ff800`) and exact `GIT_INDEX_FILE` rollback; awaits dispatch owner execution. |

---

## 2. Claim-by-Claim Provenance Table

| Claim ID | Exact Claim Stated in Release | Primary Source Path & Key | Verified Value / Witness |
|---|---|---|---|
| **C-01** | Mounted E19 established baseline session assurance on HABS | `research/challenger_neon/RESULTS.json` -> `mounted_e19_e20_baseline_reference.E19` | Workflow `47458157945`, `109` sessions, `4,195` queries, `ge80 = 0.9083` (`[0.8532, 0.9541]`), `worst_modality_cov = 0.9409`, `wid = 10.08` (`pop_s` units), folds `[29, 27, 30, 26]` |
| **C-02** | Mounted E20 excluded practical neural concordance gain over ratings | `research/challenger_neon/RESULTS.json` -> `mounted_e19_e20_baseline_reference.E20` | Workflow `47460183328`, `203` PIDs, `252` videos, `T3 - T2 = +0.00015` (`[-0.00469, +0.00650]`), crossed `-0.00153` |
| **C-03** | E24-B resolves historical E23-B `75%` `w_max` infeasibility on 60+6 BDFs | `research/challenger_neon/RESULTS.json` -> `local_e24b_bdf_e2e` vs `local_e23b_bdf_e2e` | `E23B_USEFUL_CERT` `useful_cov = 0.2000` (`wmax_infeas = 0.7500`) vs `E24B_CAPPED_NESTED` `useful_cov = 0.9167`, `useful_ge80 = 0.9167 [0.8500, 0.9833]`, `finite_avail = 1.0000` |
| **C-04** | `E24B_CAPPED_NESTED` cuts width `97.66%` vs `E19` and `64.11%` vs `B_SIMPLE` on 60+6 BDFs | `RESULTS.json` -> `local_e24b_bdf_e2e.E24B.analysis.comparisons_vs_e19` & `diagnostic_prior_art_comparisons` | `3,522.17` vs `E19` `150,237.96` (`width_ratio = 0.02344`, `[0.01922, 0.02949]`, `width_p_holm = 0.001998`); vs `B_SIMPLE` `9,813.00` (`ratio = 0.3589`, `[0.2945, 0.4504]`) |
| **C-05** | `E24B_FIT_SELECTOR_CAPPED` also passes M=2 Holm gate without CAL leakage | `RESULTS.json` -> `local_e24b_bdf_e2e.E24B.analysis.selection_safety_audit` | `wid = 3,526.63` (`width_ratio = 0.02347`, `width_p_holm = 0.001998`); Folds `0, 2, 3` (`F=9,9,8`) disqualified `+inf` -> `P2_C1_CAPPED`; Fold `1` picked `P1_B_SIMPLE_CAPPED` |
| **C-06** | `E24B_DISCARD_CAP` exposes selective refusal eliminated by capped nesting | `RESULTS.json` -> `local_e24b_bdf_e2e.E24B.analysis.arms.E24B_DISCARD_CAP` | `formal_ge80 = 0.9333` vs `useful_ge80 = 0.4500`, `finite_avail = 0.5000`, `selective_refusal_flag = True` (`30/60` clusters) |
| **C-07** | Width-capped useful coverage is non-monotonic in `q` | `THEOREM_USEFUL_ASSURANCE_AND_IMPOSSIBILITY.md` & `physiotrust/tests/test_campaign_e24b.py` | `s=1, w_max=3.0, e=(0.8, 1.4, 2.4)`: `q=1.0 -> 1/3`, `q=1.45 -> 2/3`, `q=2.5 -> F=1.0, U=0.0` |
| **C-08** | Saturation at `C_max` satisfies `1 - delta - P(T_new = +inf)` & `min(k, F)/(m + 1)` | `THEOREM_CAPPED_ASSURANCE_AND_FEASIBILITY.md`, `RESULTS.json` -> `min_k_F_over_m1_9cases` & `wmax_capped_vs_discard_sweep` | All 9 discrete edge cases verified (`m19_k18_F10` -> `0.5000`); `Uniform[0,L]` MC: Capped `0.8590 >= 0.8200` vs Discard `0.4360`; `w_max=6.0`: Capped `0.8329` vs Discard `0.0000` |
| **C-09** | `B_SIMPLE` `0.145x`/`0.065x` BDF gain is driven by ECG scale spike and flips to `1.9547x` on tail cliffs | `RESULTS.json` -> `b_simple_root_cause` & `simulation_9regime` | `rr_mad` (`c_5 = 8.07e-5`) dominates `54/75` E19 CAL draws (`q_cal = 460,093`); Regime 5 (`Tail_discontinuities`): `B_SIMPLE = 1.9547x` vs `C1 = 0.9925x`, `FIT_SELECTOR = 1.0000x` |
| **C-10** | Exchangeability breaks under MNAR missingness | `RESULTS.json` -> `simulation_9regime.regimes.Measurement_related_missingness` | All 5 arms drop below `0.85` `ge80`: `E19=0.814`, `B_SIMPLE=0.829`, `C1=0.843`, `C2=0.843`, `FIT_SEL=0.829` |
| **C-11** | FIT-only selection preserves `4/4` HABS fold feasibility where LTT starves | `THEOREM_USEFUL_ASSURANCE_AND_IMPOSSIBILITY.md`, `test_campaign_e24b.py` | `[29, 27, 30, 26]` & `[19, 21, 23, 17]`: `m>=9` passes `4/4` & `4/4`; LTT `0.90^17=0.16677`, `0.90^26=0.06461`, `0.90^29=0.04710` (min `m=22/29/36`) |
| **C-12** | All 7 Referee P0 findings (`6.1`–`6.7`) and 5/5 Negative Controls pass | `REFEREE_P0_WITNESSES.md`, `RESULTS.json` -> `p0_witnesses_summary` & `local_e24b_bdf_e2e` | `6.1` (`0/5` vs E23-B `5/5`), `6.2` (`pb=5.0` vs `pool=7.0`), `6.3` fail-closed, `6.4` (`0.0` diff), `6.5` (Folds `0,2,3`), `6.6` (`DISCARD`), `6.7` (`width_ratio` Holm); `9/9` tests OK (`291.010s`) |
| **C-13** | 8-State Minimum Sufficient Evidence Engine covers all 8 states | `physiotrust/evidence_engine_neon.py`, `RESULTS.json` -> `evidence_engine_neon` | `python -m physiotrust.evidence_engine_neon --scenario all` -> `all_8_states_covered = True` (exit `0`) |
| **C-14** | Prior art & competitor deltas verified against public sources | `COMPETITOR_AND_LITERATURE_TRANSFER.md` (Sections 19–21, 24) | 11 papers (incl. InfoSP/InfoSCOP, Gao ICML 2025, Janisch ML 2024); live Dec 6 `ls-remote` on T19 (`09fc4dd5`), T36 (`0e32dcd4`), T24 (`4f0f7602`), T11 (`9a6cd68b`), T13 (`5f62f7b0`), T04 (`NOT_LOCATED`); Guarino/Gerster verified |
| **C-15** | Collision-free overlay, immutable baselines & GPU budget | `CANDIDATE_MANIFEST.json`, `DISPATCH_MANIFEST.json`, `DISPATCH_APPROVAL_E24B.md` | `0` collisions on `origin/main` (`327ff800`); `process.py` untouched (`99297dc0`); `E22-B` (`840b5b6f`) & `E23-B` (`b5b25cca`) untouched; `2.1 / 40.0` GPUh (`0` GPUh used by CPU E24-B) |
