# Referee Findings & Section 5.1–5.6 / Section 10 Disposition (E22-B & E23-B)

Part I preserves the exact E22-B (`CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`) Referee Findings 3.1–3.6 disposition; Part II documents the newly enforced E23-B (`CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc`) Sections 5.1–5.6 and Section 10 erratum resolutions.

---

## Part I — E22-B Findings 3.1–3.6 & Section 6 (Frozen & Cleared `PHASE2_CLEAR_E22B`)

- **3.1 Nominal vs Usable Support:** `_audit_support_prefix` tracks `nominal_slots_consumed`, `valid_support_rows`, `effective_calibration_info`, `missing_support_slots`, `repeated_support_orders`; E22-B 60-BDF E2E verifies `5.00` nominal vs `4.55` usable on `C2`.
- **3.2 Matched Population Under Abstention:** `matched_population_audit` tracks `all_eligible_participants`, `common_finite_participants`, `stricter_no_selective_refusal`; verified by `test_finding_3_2_selective_inf_refusal_trap`.
- **3.3 E19 Parity:** `test_finding_3_3_exact_c22b_vs_c19_stage_d_parity` confirms `1e-12` parity vs `campaign_e19.analyse`; `MOUNTED_E19_REFERENCE` pinned (`47458157945`, `109`/`4195`, `85c7cded...`).
- **3.4 4-Tier Inference:** `efficiency_inference_audit` emits `binomtest` + 4 tiers; all 4 tiers exercised across BDF/standalone/unit tests.
- **3.5 Failure Decomposition:** `useful_coverage_rate + statistical_miscoverage_rate + measurement_or_inf_abstention_rate == 1.0` exact across 10 coords and 4 modalities.
- **3.6 & Sec 6:** `selection_safety_audit`, `m_eff=17` MC test (`300` trials), and `B_SIMPLE_QUANTILE_BOX` outside Holm (`C1` beats `B_SIMPLE` `0.5878x` under skewed cliff `seed=20261205`).

---

## Part II — E23-B Sections 5.1–5.6 & Section 10 Erratum (`CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc`)

### Section 5.1 — Endpoint-Consistent Advancement (Zero ISC Cross-Borrowing)
- **Code & Scorer:** `campaign_e23b` defines `width_ratio` as the prespecified primary efficiency endpoint (`width_ratio <= 0.85` AND `width_p_holm < 0.05` on `width_ratio` itself; Holm-Bonferroni over `{E23B_FIT_SELECTOR, E23B_USEFUL_CERT}`), keeping `isc_ratio` (`isc_p_holm`) strictly exploratory. `score_e23b._validate_comparison_node` explicitly refuses `holm_p_cross_borrowed_from_isc` and `holm_rejected_cross_borrowed` (`test_5_1_endpoint_consistent_advancement_blocks_isc_cross_borrowing`).

### Section 5.2 — Query-Level Matched Refusal Audit
- **Code & Scorer:** `build_query_level_matched_audit` emits `all_eligible_query_keys_count`, `common_finite_query_keys_count`, `candidate_only_unavailable_queries`, `baseline_only_unavailable_queries`, `both_unavailable_queries`, `coordinate_availability_deltas`, `matched_query_level_width`, `matched_participant_level_width`, and `query_selective_refusal_flag`. `test_5_2_query_level_refusal_audit_catches_intra_participant_refusal` proves a `10/10` participant-finite arm can still refuse `20/40` queries (`query_selective_refusal_flag = True`). In E23-B 60-BDF E2E, `E23B_USEFUL_CERT` transparently triggers `query_no_selective_refusal = False` when `w_max` rejects `75%` of queries.

### Section 5.3 — Strict `np.isfinite()` Support Accounting
- **Code:** `_audit_support_prefix_strict` filters `1..k_nom` using `np.isfinite()` (rejecting `+-inf` and `NaN`) and deduplicates by slot order (`duplicated_slot_ids`, `missing_slot_ids`, `effective_calibration_info <= 1.0`). Verified in `test_5_3_strict_isfinite_support_accounting` (`observed_rows=5`, `unique_valid_slots=3`, `nonfinite_inf_cells=2`, `nan_cells=10`, `effective_calibration_info=0.56`).

### Section 5.4 — Aggregate vs. Per-Query E19 Parity Separation
- **Code & Scorer:** `check_incumbent_e19_parity` explicitly separates `aggregate_e19_parity` from `per_query_prediction_parity_available_in_mounted_e19_receipt = False` (verified by `score_e23b` and `test_e23b_bdf_e2e_and_score`).

### Section 5.5 — Distribution Efficiency Metrics
- **Code:** `_paired_efficiency_stats` emits `ratio_of_means`, `ci95_mean_ratio`, `median_participant_ratio`, `fraction_improving_lt_1p0`, `fraction_improving_ge_15pct`, `fraction_deteriorating_gt_15pct`, `exact_sign_test_p_vs_1p0`, and `exact_sign_test_p_vs_0p85`. `test_5_5_distribution_metrics_sign_test_vs_ratio_of_means` verifies divergence between mean ratio (`> 1.0`) and median/sign-test (`< 1.0`, `p < 1e-5`).

### Section 5.6 & Section 10 — Formal vs. Useful Separation & Erratum Fix
- **Code & Proofs:** `_eval_arm_session`, `_aggregate_arm`, and `score_e23b` enforce `useful_coverage <= finite_availability` and `session_fraction_useful_ge80 <= session_fraction_formal_ge80` (`+inf` never counts as useful), verified in `test_5_6_and_sec8_9_nonmonotonicity_and_formal_vs_useful_separation` and `THEOREM_USEFUL_ASSURANCE_AND_IMPOSSIBILITY.md`.
- **Section 10 Erratum Fixed:** Corrected `[29,27,30,26]` vs `[19,21,23,17]` feasibility (`4/4, 4/4, 2/4` vs `4/4, 3/4, 0/4`), exact binomial values (`0.90^17=0.16677`, `0.90^26=0.06461`, `0.90^29=0.04710`), and zero-error LTT `min m = 22, 29, 36` (verified by `test_sec10_exact_meff_and_ltt_math`).
