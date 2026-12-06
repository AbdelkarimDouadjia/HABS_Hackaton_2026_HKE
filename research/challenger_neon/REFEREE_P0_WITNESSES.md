# Referee P0 Findings `6.1`–`6.7` & Executed Code Witnesses — Campaign E24-B (Neon / CHALLENGER_B)

**Applies to:** Superseded historical `E23-B` (`CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc`, Phase 2 `5c5bc35979a4157733b9817bba3f6a92b67fa345`), verified clean baseline `E22-B` (`CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`), and constructive successor **`E24-B`** (`CODE_E24B_SHA = 53737fcae09b736747c37df9fe64546027060953`, `campaign_e24b.py`, `score_e24b.py`, `test_campaign_e24b.py`).

All witnesses below were directly executed in `physiotrust.tests.test_campaign_e24b` (`Ran 9 tests in 291.010s — OK`) and `RESULTS.json` (`p0_witnesses_summary` + `local_e24b_bdf_e2e`).

---

## Summary Matrix (`6.1`–`6.7`)

| Finding | Defect in Historical `E23-B` (`b5b25cca`) | Status in Frozen `E22-B` (`840b5b6f`) | Executed Fix in `E24-B` (`53737fca`) | Executed Witness (`test_campaign_e24b` / `RESULTS.json`) |
|---|---|---|---|---|
| **P0 `6.1`** | `_eval_arm_session` compared raw `err` against `half * units` (`u_e` mismatch whenever `units != 1.0`) | **Clean** (`u_e = err_mat * units` vs `w_full = half * units`) | Strict unit-consistent residual `u_e = err * units` vs `2 * h_j` (`[y_hat +/- h_j]` inside `C24B._eval_arm_session`) | `err=1.5, sig=1.0, q=1.0, scale=1.0, units=2.0`: **`E22-B = 0/5`**, **`E23-B = 5/5` (false coverage)**, **`E24-B = 0/5`** (`w6_1_units_consistency`) |
| **P0 `6.2`** | Pooled aggregation could diverge silently from participant-balanced reporting under unequal bag sizes | Uniform `K=5` BDFs; participant-level reporting | Explicitly computes and logs `wid_participant_balanced`, `wid_query_pooled`, and `wid_coordinate_balanced` side-by-side (`matched_population_audit` + `query_level_matched_audit`) | Participant `P0` (`1` query, `sig=0.5`) + `P1` (`3` queries, `sig=4.5`) -> **`wid_participant_balanced = 5.0`**, **`wid_query_pooled = 7.0`**, **`wid_coordinate_balanced = 7.0`** (`w6_2_aggregation_parity`) |
| **P0 `6.3`** | `score_e23b` trusted some precomputed summary comparisons without full raw re-derivation | Verified manifest & `SHA256SUMS.txt` | `score_e24b` is **100% fail-closed**: recomputes ratios, bootstrap CIs, Holm p-values, advancement gates, and decision directly from raw receipt arrays, rejecting bool-as-numeric, `NaN`, missing provenance, and contradictions | Tampered `decision`, `width_p_holm`, or `session_fraction_formal_ge80` rejected with `status="refused"` (`NO_GO_TECHNICAL`); omitted `extraction`/`population` refused (`eye_access_violations_not_zero`) |
| **P0 `6.4`** | Adaptive `useful_cert` / issued widths risked peeking at post-prediction `np.isfinite(err)` availability | Fixed `K=5` slots (`0` outcome peeking) | Strictly separates **prediction-time eligibility (`req_mask`, prefix `t <= k_stop`)** from post-prediction `np.isfinite(err)` inside `C24B.audit_future_mask_invariance_nc` | Flipping post-prediction missingness mask yields **`hw_max_abs_diff = 0.0`**, **`cert_state_diff_count = 0`**, `passed = True` (`NC_FUTURE_MASK_INVARIANCE`) |
| **P0 `6.5`** | Inner `FIT` CV treated `+\infty` and `m_eff < 9` identically in candidate comparison | Fixed `C1`/`C2` (no 3-way inner `FIT` selector) | Explicitly tags **`genuinely_infinite_scores`** (`F < k_inner`) vs **`insufficient_inner_cal`** (`m_eff < 9`), disqualifying `+\infty` candidates from `FIT` selection and failing back to `P2_C1_CAPPED` | Folds `0, 2, 3` (`F=9,9,8 < k=10` in inner `FIT`) tagged **`genuinely_infinite_scores`** and disqualified cleanly; Fold `1` (`F=10`) selected `P1_B_SIMPLE_CAPPED` (`width=1104.52`); `NC_SMALL_M8_ABSTENTION` returns exact `+inf` (`m_eff=8`) |
| **P0 `6.6`** | Width-capped refusal (`wmax_infeasibility_rate = 0.7500`) risked hiding selective refusal behind raw conditional metrics | No `w_max` drop | Enforces **`matched_population_audit`** (participant-level), **`query_level_matched_audit`** (query-level `query_selective_refusal_flag`), and **`E24B_DISCARD_CAP`** negative reference arm alongside **`E24B_CAPPED_NESTED`** | On 60-BDF E2E: `E24B_DISCARD_CAP` exposes **`selective_refusal_flag = True`**, **`valid_clusters = 30/60`**, `useful_ge80 = 0.4500`; `E24B_CAPPED_NESTED` achieves **`selective_refusal_flag = False`**, **`finite_avail = 1.0000`**, `useful_ge80 = 0.9167` |
| **P0 `6.7`** | `score_e23b` / documentation referenced ISC alongside width without locking one primary Holm endpoint | Preserved `E22` protocol; tested `C1`/`C2` | Locks **`width_ratio`** (over **`width_p_holm`** across `M=2` primary arms: `E24B_CAPPED_NESTED`, `E24B_FIT_SELECTOR_CAPPED`) as the sole primary Holm endpoint; marks `isc_ratio` strictly **`exploratory_only: True`** | Both primary arms pass `width_ratio = 0.02344 / 0.02347`, `width_p_holm = 0.001998 < 0.05`; `score_e24b` refuses any discrepancy between `width_p_holm` and recomputed Holm p-value |

---

## Reproduction Command (Repo-Only Synthetic Fixture)

```powershell
$env:PYTHONPATH = "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
Set-Location F:/HABS_Competition_Sprint_2026/arena-neon-20261205
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -u -m unittest physiotrust.tests.test_campaign_e24b -v
# Verified: Ran 9 tests in 291.010s — OK
```
