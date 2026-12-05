# FREEZE E22-B: Collision-Free Tail-Equalized Lagrangian & Policy-Calibrated Adaptive Session-Fraction Assurance

**Frozen:** 2026-12-05 | **Branch:** `research/arena-neon-20261205` | **Device:** CPU (no GPU claim) | **Wall Budget:** 3,300 s

## 1. Operational Question & Population Parity

Can **FIT-only tail-equalized coordinate weighting** (`C1_LAGRANGIAN_TAIL_BOX`) and **FIT-only causal prefix stopping with end-to-end CAL calibration** (`C2_ADAPTIVE_TAIL_ASSURED`) reduce joint session-fraction interval width or interval score (ISC) by **at least 15%** (`ratio <= 0.85`) against `E19_INCUMBENT`, while resolving Referee Findings `3.1–3.6` and comparing against the prior-art uniform-quantile comparator `B_SIMPLE_QUANTILE_BOX`?

- **Population parity:** exact E16/E19 Day-2 held-out split (`K = 5` nominal support for fixed arms, `DAY = 2`, `J = 10` physiological targets across `EEG`, `ECG`, `EDA`, `Respiration`; mounted expectation `109` Day-2 sessions, `4,195` queries, query key `85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`).
- **Exact E19 incumbent parity (Finding 3.3):** `E19_INCUMBENT` numerically reproduces `campaign_e19.analyse` Stage D (`SESSION_FRAC_80_90`) identically on identical Day-2 inputs, and on `organizer_mount` validates against pinned run `47458157945` (`incumbent_e19_parity_check`).
- **Session-fraction target:** `epsilon = 0.20` (>=80% finite queries covered per session) at `delta = 0.10` (>=90% participant reliability via exact rational `Fraction` `session_fraction_quantile`, participant-deduplicated).
- **Artifacts:** `physiotrust_e22b_study.json`, `PHYSIOTRUST_E22B_COVERAGE.json`, `SHA256SUMS.txt`.
- **Zero leakage & zero eye/C1 access:** `cohort_filter` excludes Cohort 1 before outcome access; `raw/guard.py` enforces `eye_access_violations == 0`.

## 2. Candidate Arms & Prior-Art Comparator

### 2.1 `E19_INCUMBENT` (Primary Reference)
- Fixed nominal budget `K = 5`, M18 point predictions & personal scale `sigma(rec, tau, tau_raw)` from FIT `DayPopulation`, uniform median normalizers `c_j` from FIT 2-fold cross-fit (`w_j = 1.0`).
- Joint max-score `S_i(q) = max_{j in finite} |e_{i,q,j}| / (sigma_{i,j} * c_j)` preserving `+inf` separately from `NaN`; CAL threshold via `session_fraction_quantile(epsilon=0.20, delta=0.10)`.

### 2.2 `C1_LAGRANGIAN_TAIL_BOX` (Primary Arm 1)
- Keeps M18 predictions, `sigma`, `c_j`, and CAL participant-bag calibration identical to `E19_INCUMBENT` (preserving exact finite-sample exchangeability).
- Uses **ONLY FIT 2-fold OOF residuals** `r_{i,j} = |e_{i,j}| / sigma_{i,j}` and FIT scale medians `bar_sigma_j` (never `CAL`, `HELD`, or `units`) to solve the convex water-filling Lagrangian over GCM-convexified empirical upper-tail quantiles `Q_j(1 - alpha_j)` on `alpha in [0.004, 0.060]` with quadratic EB penalty `0.5 * gamma_j * (alpha_j - 0.020)^2` and exact dual bisection `sum_j alpha_j = B = 0.020 * J`, followed by EB log-shrinkage of `Q_j(1 - alpha_j^*) / c_j` toward `1.0` (`nu = 50`), safe box `[0.05, 20.0]`, geometric-mean normalization `prod_j (w_j^*)^{1/J} = 1.0`, and degenerate/zero-residual fallback `w_j^* = 1.0`.

### 2.3 `C2_ADAPTIVE_TAIL_ASSURED` (Primary Arm 2)
- Uses **FIT-only** `w_j^*` AND **FIT-only** causal stopping threshold `tau_stop` (`k_stop in {3..10}`, strictly prefix-causal on support rows and prefix `sigma` for orders `<= k`, never inspecting `k > k_stop` or held outcomes), applied identically on CAL and HELD sessions, calibrating global `q_cal_adaptive` end-to-end across CAL participant bags (`session_fraction_quantile(0.20, 0.10)`).

### 2.4 `B_SIMPLE_QUANTILE_BOX` (Diagnostic Prior-Art Comparator; Outside Holm Family)
- Fixed `K = 5`, uses **FIT-only** uniform-`alpha = 0.020` empirical quantile weights `w_j^{simple} = EB_shrink(Q_j^{FIT}(0.98) / c_j)` normalized to geometric mean `1.0` (with identical degenerate fallback `1.0`), calibrated on CAL via `session_fraction_quantile(0.20, 0.10)`.
- Reported in `diagnostic_prior_art_comparisons` (`C1_vs_B_SIMPLE_QUANTILE_BOX`, `B_SIMPLE_QUANTILE_BOX_vs_E19`) outside the primary 2-arm Holm-Bonferroni family `{C1, C2}`.

## 3. Pre-Outcome Referee Clarifications (Findings 3.1–3.6)

- **3.1 Support Symmetry Audit (`_audit_support_prefix`):** Called identically on every arm (`k_nom = 5` for fixed arms, `k_nom = k_stop` for `C2`); separates `nominal_slots_consumed`, `valid_support_rows`, `valid_support_obs_by_modality`, `valid_support_rows_by_modality`, `effective_calibration_info`, `missing_support_slots`, `repeated_support_orders`, and `policy_stopping_point`. Never equates `nominal_slots = 5` with `usable_support = 5`.
- **3.2 Matched Efficiency Under Abstention (`matched_population_audit`):** Reports `all_eligible_participants`, `common_finite_participants`, `candidate_only_refusal_participants`, `baseline_only_refusal_participants`, `both_refused_participants`, overall and participant-balanced finite availability & useful coverage, matched-finite widths/ISCs, `selective_refusal_flag` (`candidate_only_refusal_participants > 0`), and `stricter_no_selective_refusal`. Paired efficiency ratios are computed strictly on `common_finite_participants`, and `stricter_no_selective_refusal` is enforced for advancement.
- **3.3 Incumbent E19 Parity:** Verified numerically against `C19.analyse` and `MOUNTED_E19_REFERENCE` (`47458157945`) when `mode == "organizer_mount"`.
- **3.4 Statistical vs Practical Superiority (`efficiency_inference_audit`):** Labels bootstrap inference `"asymptotic_participant_cluster_percentile_bootstrap_not_exact_finite_sample"`, reports `p_boot_vs_1p0`, `p_boot_vs_0p85`, `ci95`, `scipy.stats.binomtest` `exact_sign_test_p_vs_1p0` and `exact_sign_test_p_vs_0p85`, and 4-tier `efficiency_evidence_tier` (`confidence_supported_ge_15pct`, `point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct`, `improvement_over_1p0_below_15pct_margin`, `no_statistically_supported_improvement`).
- **3.5 Modality Protection & Failure Decomposition:** Every arm emits `coordinate_failure_decomposition` (10 targets) and `modality_failure_decomposition` (4 modalities) satisfying `useful_coverage_rate + statistical_miscoverage_rate + measurement_or_inf_abstention_rate == 1.0` alongside `finite_target_rate`, `natural_missing_rate`, `formal_coverage_rate`, `wid`, `isc`, and deltas vs `E19_INCUMBENT`.
- **3.6 Selection Safety Audit (`selection_safety_audit`):** Records strict FIT-only parameter selection, single-pass CAL calibration, HELD adjudication only, deployment recalibration requirement, and exact `m_eff` bounds (`9` single-policy at `delta=0.10`, `19` two-policy Bonferroni at `delta=0.05`, `17` historical complete-required `min_m_eff`).

## 4. Negative Controls, Holm-Bonferroni & Decision Rules

- **3 Mandatory Negative Controls:** `NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*`), `NC_CAUSAL_PERTURBATION` (`k > k_stop` -> `max |diff| == 0.0`), `NC_SMALL_M8_ABSTENTION` (`m_eff = 8` -> exact `+inf`).
- **Holm-Bonferroni (`BOOT = 1000`, `seed = 20261205`, 2 primary arms `{C1, C2}`, FWER `0.05`):**
  An arm advances iff: (1) `ci95[0] >= 0.85`, (2) `finite_availability >= 0.70`, (3) `min_m_eff >= 9`, (4) `worst_modality_cov >= E19 - 0.02`, (5) `width_ratio <= 0.85` OR `isc_ratio <= 0.85` AND `p_holm < 0.05`, (6) `stricter_no_selective_refusal` (`candidate_only_refusal_participants == 0`), and (7) all 3 negative controls pass.
- **Fallback & Decisions (`score_e22b.py`):** Prefer `C2` over `C1` only if both pass and `C2` achieves `<= C1` width or ISC; otherwise fall back to `C1`; if both fail, retain `E19_INCUMBENT` (`NEGATIVE_RESULT`). `PROMOTE_TO_CHAMPION` requires `organizer_mount` + verified external `trusted_provenance` + `SHA256SUMS.txt` + `incumbent_e19_parity_check`. Local fixtures yield at most `PROVISIONALLY_STRONG_LOCAL_ONLY`. Technical/parity/NC/bypass failures yield `NO_GO_TECHNICAL` or `refused`.
