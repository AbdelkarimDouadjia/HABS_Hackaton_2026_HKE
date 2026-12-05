# Frozen Protocol — PhysioTrust E23-B (Selection-Safe Adaptive Hierarchical & Minimum Sufficient Evidence Assurance)

**Status:** FROZEN PRE-OUTCOME SPECIFICATION (`E23-B`, distinct collision-free successor to `E22` / `E22-B`).
**Scope:** Pinned non-Cohort-1 organizer mount release (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded prior to outcome access; eye streams hard-blocked via `raw/guard.py` (`eye_access_violations == 0`).

---

## 1. Candidate Arms & Policy Selection Architecture

1. **`E19_INCUMBENT`:** Exact Stage-D baseline (`K=5`, uniform median-$c_j$ normalization, M18 predictors, Day-2 participant-bag `session_fraction_quantile(epsilon=0.20, delta=0.10)`).
2. **`B_SIMPLE_QUANTILE_BOX`:** Prior-art uniform-$\alpha$ quantile scaling comparator ($w_j^{\text{simple}} = Q_j^{\text{FIT}}(0.98) / c_j$, EB-shrunk, geometric mean 1, `K=5`), evaluated strictly **outside** the primary 2-arm Holm family.
3. **`C1_LAGRANGIAN_TAIL_BOX` & `C2_ADAPTIVE_TAIL_ASSURED`:** Reference E22-B arms (`K=5` FIT-only GCM+EB Lagrangian `w_star`, and causal prefix stopping `k_stop in {3..10}` at FIT `tau_stop` with end-to-end CAL recalibration), also tracked as reference comparators outside the E23-B primary Holm family.
4. **`E23B_FIT_SELECTOR` (Primary Arm 1 in 2-arm Holm family):**
   - Strictly inside `FIT` (`CAL` and `HELD` untouched), split `FIT` into 3 participant-disjoint groups `(fit_tr, fit_inner_cal, fit_inner_val)`.
   - Candidate policy set $\Pi = \{\text{P0\_E19\_UNIFORM}, \text{P1\_B\_SIMPLE\_QUANTILE}, \text{P2\_C1\_LAGRANGIAN}, \text{P3\_C2\_ADAPTIVE}\}$.
   - Fit candidate parameters on `fit_tr`, calibrate inner conformal threshold $q_{\text{inner}}(\pi)$ once on `fit_inner_cal` (`epsilon=0.20, delta=0.10`, zero threshold reuse), evaluate operational finite width (`mean_j 2 * q_inner * sigma * sc * units`) and empirical `session_fraction_ge80` on `fit_inner_val`, and select one winning policy $\hat{\pi}_{\text{FIT}}$ before touching `CAL`.
   - Refit only $\hat{\pi}_{\text{FIT}}$ on full `FIT` and calibrate **once** across `CAL` participant bags ($K_{\text{CAL}} = 1 \implies \min m_{\text{eff}} = 9$).
5. **`E23B_USEFUL_CERT` (Primary Arm 2 in 2-arm Holm family):**
   - Prespecified width-capped useful-prediction certificate atop `E23B_FIT_SELECTOR` using a FIT-only frozen per-query mean-width cap $w_{\max}$.
   - Separates `ISSUED_USEFUL_CERT` (finite and width $\le w_{\max}$), `INFEASIBLE_EXCEEDS_WMAX` (finite $q_{\text{cal}}$ but width $> w_{\max}$, withheld as not useful), and `INSUFFICIENT_CAL_M_EFF` ($q_{\text{cal}} = +\infty$).
   - Preserves `useful_coverage_rate + statistical_miscoverage_rate + measurement_or_inf_abstention_rate == 1.0`.

## 2. Mandatory Negative Controls (4 Controls)

1. **`NC_INVERTED_TAIL_WEIGHTS`:** `1 / w_j^*` must degrade efficiency (`width_ratio > 1.0` relative to `C1` / `E23B_FIT_SELECTOR`).
2. **`NC_CAUSAL_PERTURBATION`:** Corrupting support/sigma/outcomes strictly for $k > k_{\text{stop}}$ yields `k_stop_diff == 0`, `pred_max_abs_diff == 0.0`, `half_width_max_abs_diff == 0.0`.
3. **`NC_SMALL_M8_ABSTENTION`:** Slicing CAL to $m_{\text{eff}} = 8$ forces exact $+\infty$ (`is_infinite == True`).
4. **`NC_CAL_SELECTION_LEAKAGE`:** Demonstrates empirically at $m_{\text{eff}} = 17$ that naive post-hoc CAL policy selection degrades empirical validity below $1 - \delta = 0.90$ whereas FIT-only selection preserves $\ge 0.90$, and 2-policy CAL Bonferroni ($\delta/2 = 0.05$) abstains $+\infty$.

## 3. Section 5 & Section 8–10 Contracts

- **5.1 Endpoint-Consistent Advancement:** `width_ratio` is the prespecified primary efficiency endpoint (`width_ratio <= 0.85` AND `width_p_holm < 0.05` on `width_ratio` itself; `BOOT=1000`, `seed=20261205`, Holm across `{E23B_FIT_SELECTOR, E23B_USEFUL_CERT}`). `isc_ratio` (`isc_p_holm`) is logged strictly as a secondary exploratory endpoint and never substitutes for `width_p_holm`. Additional gates: `session_fraction_formal_ge80` CI LB `>= 0.85`, `finite_availability >= 0.70`, `min_m_eff >= 9`, `worst_modality_cov >= E19 - 0.02`, `stricter_no_selective_refusal == True`, `nc_inverted_beaten == True`.
- **5.2 Query-Level Matched Refusal Audit (`query_level_matched_audit`):** Reports `all_eligible_query_keys_count`, `common_finite_query_keys_count`, `candidate_only_unavailable_queries`, `baseline_only_unavailable_queries`, `both_unavailable_queries`, `coordinate_availability_deltas`, `matched_query_level_width`, `matched_participant_level_width`, and `query_selective_refusal_flag`.
- **5.3 Strict Finite Support Accounting (`_audit_support_prefix_strict`):** Uses `np.isfinite()` strictly over unique in-range support slots `1..k_nom`, tracking `observed_rows`, `unique_valid_slots`, `nonfinite_inf_cells`, `nan_cells`, `duplicated_slot_ids`, `missing_slot_ids`, and `effective_calibration_info <= 1.0`.
- **5.4 Baseline Parity Separation:** Emits `aggregate_e19_parity` and `per_query_prediction_parity_available_in_mounted_e19_receipt = False`.
- **5.5 Distribution Metrics:** Emits `ratio_of_means`, `ci95_mean_ratio`, `median_participant_ratio`, `fraction_improving_lt_1p0`, `fraction_improving_ge_15pct`, `fraction_deteriorating_gt_15pct`, `exact_sign_test_p_vs_1p0`, `exact_sign_test_p_vs_0p85`, `p_boot_vs_1p0`, `p_boot_vs_0p85`, `tier`, and explicit `"asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample"` label.
- **5.6 & Sec 8–10 Formal vs. Useful Separation & Exact `m_eff` Math:** Separates `formal_coverage`, `finite_coverage`, `useful_coverage`, `session_fraction_formal_ge80`, `session_fraction_useful_ge80`, `wmax_useful_event_rate`, `wmax_infeasibility_rate`, and `cal_insufficient_rate`. Exact finite-sample and LTT feasibility bounds:
  - Single FIT-selected policy ($\delta=0.10$, $\min m_{\text{eff}} = 9$): `[29,27,30,26]` passes `4/4`; `[19,21,23,17]` passes `4/4`.
  - 2-policy Bonferroni ($\delta/2=0.05$, $\min m_{\text{eff}} = 19$): `[29,27,30,26]` passes `4/4`; `[19,21,23,17]` passes `3/4`.
  - 3-policy Bonferroni ($\delta/3=0.0333$, $\min m_{\text{eff}} = 29$): `[29,27,30,26]` passes `2/4`; `[19,21,23,17]` passes `0/4`.
  - LTT Hoeffding-Bentkus at $r_0 = 0.10$ with 0 failures: $0.90^{17} = 0.16677$, $0.90^{26} = 0.06461$, $0.90^{29} = 0.04710$; exact $\min m$ for $0.90^m \le \alpha$ is $22$ ($\alpha=0.10$), $29$ ($\alpha=0.05$), and $36$ ($\alpha=0.025$).
