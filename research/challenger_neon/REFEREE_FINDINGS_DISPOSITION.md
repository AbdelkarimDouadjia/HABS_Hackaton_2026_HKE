# Referee Findings Disposition — E22-B (`CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`)

Each of Referee Findings **3.1–3.6** and **Section 6** is resolved directly in code (`physiotrust/campaign_e22b.py`, `physiotrust/score_e22b.py`), verified by unit/adversarial tests (`physiotrust/tests/test_campaign_e22b.py`, `10/10 OK`), and populated in `research/challenger_neon/RESULTS.json`.

---

## Finding 3.1 — Nominal vs. Usable Support Asymmetry

- **Resolution (`campaign_e22b._audit_support_prefix`, `_aggregate_arm`, `score_e22b._validate_arm_node`):**
  - `_audit_support_prefix(sup_df, k_nom)` is called identically across every fixed arm (`k_nom=5`: `E19_INCUMBENT`, `C1_LAGRANGIAN_TAIL_BOX`, `B_SIMPLE_QUANTILE_BOX`, `NC_INVERTED_TAIL_WEIGHTS`) and adaptive `C2_ADAPTIVE_TAIL_ASSURED` (`k_nom=k_stop`).
  - Separately tracks `nominal_slots_consumed`, `valid_support_rows`, `valid_support_obs_by_modality`, `valid_support_rows_by_modality`, `effective_calibration_info` (`finite_cells / (k_nom * J)`), `missing_support_slots`, `repeated_support_orders`, and `policy_stopping_point`. Never equates nominal `5` with usable `5`.
- **Tests & Measured Output:**
  - `test_finding_3_1_support_asymmetry_never_equates_nominal_5_with_usable_5` verifies `nominal_slots_consumed=5`, `valid_support_rows=3`, `missing_support_slots=2`, `repeated_support_orders=1`, `effective_calibration_info < 1.0`, `valid_support_obs_by_modality["EDA"]=4`.
  - Local 60-BDF E2E (`seed=42`): fixed arms record `mean_nominal_slots_consumed = 5.00`, `mean_usable_support = 5.00`, `eff_cal = 1.0000`, whereas `C2` records `mean_nominal_slots_consumed = 4.55`, `mean_usable_support = 4.55` (`< 5.0`).

---

## Finding 3.2 — Matched Efficiency Under Selective Abstention (`+inf` Refusal Trap)

- **Resolution (`campaign_e22b.build_matched_comparison`, `score_e22b`):**
  - Every comparison emits `matched_population_audit` tracking `all_eligible_participants`, `common_finite_participants`, `candidate_only_refusal_participants`, `baseline_only_refusal_participants`, `both_refused_participants`, `overall_finite_availability_{candidate,baseline}`, `participant_balanced_finite_availability_{candidate,baseline}`, `participant_balanced_useful_coverage_{candidate,baseline}`, `query_pooled_useful_coverage_{candidate,baseline}`, `matched_finite_{candidate,baseline}_{width,isc}`, `selective_refusal_flag`, and pre-outcome `stricter_no_selective_refusal` (`candidate_only_refusal_participants == 0`).
  - Width and ISC ratios (`width_ratio`, `isc_ratio`) are computed strictly on `common_finite_participants`.
- **Tests & Measured Output:**
  - `test_finding_3_2_selective_inf_refusal_trap` verifies that when a candidate abstains (`+inf`) on 10/20 hard participants (`[2.0]*10 + [100.0]*10`), naive ratio `2.0/51.0 = 0.039` is rejected in favor of matched `width_ratio = 1.0`, `valid_clusters = 10`, `selective_refusal_flag = True`, `stricter_no_selective_refusal = False`.
  - `score_e22b` refuses tampered selective-refusal counters (`selective_refusal_not_reflected`, `stricter_no_selective_refusal_mismatched`).

---

## Finding 3.3 — Exact E19 Incumbent Baseline Parity

- **Resolution (`campaign_e22b.MOUNTED_E19_REFERENCE`, `check_incumbent_e19_parity`, `analyse`):**
  - `E19_INCUMBENT` shares exact Stage-D construction with `campaign_e19.analyse`, matching `sessions`, `queries`, `query_key_sha256`, `cal_effective_participants_by_fold`, `fold_thresholds_tagged`, `session_fraction_ge80_rate`, `finite_availability`, `useful_and_covered_rate`, `useful_and_covered_rate_participant_balanced`, `wid`, `isc`, `mae`, `worst_modality_cov`, and `cov_by_modality`.
  - When `mounted == True`, `check_incumbent_e19_parity` verifies numerical parity against `MOUNTED_E19_REFERENCE` (`47458157945`: `109` sessions, `4,195` queries, `85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`, `ge80 = 0.908256880733945`, `wid = 10.07769923149687`, `isc = 10.913442684441595`, `worst_modality_cov = 0.9409445527741173`, `cal_effective_participants_by_fold = [29, 27, 30, 26]`).
- **Tests:** `test_finding_3_3_exact_c22b_vs_c19_stage_d_parity` proves `1e-12` numerical identity between `C22B.analyse` and `C19.analyse` on identical Day-2 data, plus `incumbent_e19_parity_check` pass/fail detection.

---

## Finding 3.4 — Statistical vs. Practical Superiority Separation

- **Resolution (`campaign_e22b._paired_efficiency_stats`, `_classify_efficiency_tier`):**
  - Preserves primary 2-arm Holm-Bonferroni (`C1`, `C2`; `BOOT=1000`, `seed=20261205`) AND emits `efficiency_inference_audit` explicitly labeled `"asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample"`, plus `p_boot_vs_1p0`, `p_boot_vs_0p85`, exact paired binomial sign tests (`scipy.stats.binomtest` on log ratios vs `1.0` and `0.85`), and 4-tier classification (`confidence_supported_ge_15pct`, `point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct`, `improvement_over_1p0_below_15pct_margin`, `no_statistically_supported_improvement`).
- **Measured Coverage of All 4 Tiers:**
  - Tier 1 (`confidence_supported_ge_15pct`): `BDF C1 vs E19` (`ratio=0.7530 [0.6798, 0.8336]`, `binom p_vs_0p85 = 6.73e-05`); `Standalone C1 vs B_SIMPLE` (`0.5878 [0.5863, 0.5893]`, `binom p = 8.27e-25`).
  - Tier 2 (`point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct`): `Standalone C2 vs E19` (`0.8302 [0.7420, 0.9254]`, `binom p_vs_1p0 = 3.21e-10`).
  - Tier 3 (`improvement_over_1p0_below_15pct_margin`): `Standalone C1 vs E19` (`0.9296 [0.9292, 0.9299]`).
  - Tier 4 (`no_statistically_supported_improvement`): `NC_INVERTED vs E19` (`2.4999` BDF; `1.2442` standalone) & `test_finding_3_4_four_tier_inference_and_binomtest`.

---

## Finding 3.5 — Modality Protection & Failure Decomposition

- **Resolution (`campaign_e22b._failure_decomposition_node`, `_aggregate_arm`, `score_e22b`):**
  - Each arm emits `coordinate_failure_decomposition` (10 targets) and `modality_failure_decomposition` (4 modalities) with `finite_target_rate`, `natural_missing_rate`, `measurement_or_inf_abstention_rate`, `statistical_miscoverage_rate`, `useful_coverage_rate`, `formal_coverage_rate`, `wid_delta_vs_e19`, `isc_delta_vs_e19`, and `useful_cov_delta_vs_e19`, enforcing the exact conservation identity:
    `useful_coverage_rate + statistical_miscoverage_rate + measurement_or_inf_abstention_rate == 1.0` (`1e-9` tolerance checked by `score_e22b`).
- **Measured Output:** `test_finding_3_5` verifies exact `1.0` sum under `NaN` missingness and `q_cal=+inf`; 60-BDF E2E verifies `1.0` sum across all 4 modalities (`EEG`/`EDA`/`Respiration`: `1.0 + 0.0 + 0.0`, `ECG`: `0.96 + 0.04 + 0.0` for `C1`).

---

## Finding 3.6 — Selection Safety Metadata & Section 6 `B_SIMPLE_QUANTILE_BOX`

- **Resolution (`campaign_e22b.analyse`, `solve_simple_quantile_weights`):**
  - Emits `selection_safety_audit` distinguishing FIT-only freeze (`["tau", "tau_raw", "c", "w_star", "w_simple", "tau_stop"]`), single-pass CAL threshold calibration, HELD evaluation, deployment recalibration requirement, and `m_eff` bounds (`9` single-policy at `delta=0.10`, `19` 2-policy Bonferroni at `delta=0.05`, `17` historical complete-required).
  - `test_finding_3_6_m17_cal_selection_vs_fit_selection_mc` (`300` trials) confirms at `m_eff=17` that single FIT-selected policies hold `>= 0.90` at `delta=0.10`, 2-policy Bonferroni `delta=0.05` abstains `+inf`, and naive CAL selection drops coverage below target.
  - `B_SIMPLE_QUANTILE_BOX` (FIT-only `Q_j(0.98)/c_j`, EB-shrunk) is logged strictly in `diagnostic_prior_art_comparisons` outside the 2-arm Holm family (enforced by `score_e22b`); under steep tail cliffs (`seed=20261205`), `B_SIMPLE` inflates to `5.5458` vs `C1` `3.2599` (`0.5878x`, `-41.2%`), while on unclipped Gaussian BDF noise `B_SIMPLE` reaches `0.1450x` vs `E19` where `C1` obeys `gamma_reg` shrinkage (`0.7530x`).
