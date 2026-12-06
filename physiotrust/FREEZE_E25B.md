# FROZEN SPECIFICATION: E25-B Feasibility-Aware MILP Frontier & Capped Nested Assurance (Neon / CHALLENGER_B)

**Status:** Frozen Revision 2 (Pre-Mounted UAC Audit Amendment) prior to any `E25-B` mounted execution (`CODE_E25B_R2_SHA` immutable once committed)  
**Branch:** `research/arena-neon-20261205` (collision-free overlay against `origin/main = da196ccca3a2b4a4571bbbe0d8b3d18652ffa1c3`, canonical fallback `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py`)  
**Supersedes for Mounted Queue:** `E24-B` (`53737fca`) and `E23-B` (`b5b25cca`), resolving Referee **P0-A through P0-H**; preserves `E22-B` (`840b5b6f`) 100% untouched as verified fallback JOB A.

---

## 1. Single Preregistered Question & Single Estimand
- **Question:** Within an exact declared-denominator operational uncertainty budget $W_{\text{fit}} = 2 \sum_{j=1}^J \omega_j b_j$ ($\omega_j = 1/J$) calibrated strictly in `FIT`-only coordinates (`0.0` outer-`CAL` or `HELD` leakage), does either matched-budget simple FIT quantile capping (`E25B_SIMPLE_QUANTILE_CAPPED`) or KKT Lagrangian tail-weight capping (`LAGRANGIAN_CAPPED`) over the capped nested family $h_j(q, x) = \min(q \cdot s_j(x), b_j)$ reduce held-out mean interval width (`width_ratio <= 0.85`, 2-arm Holm `width_p_holm < 0.05`) relative to `E19_INCUMBENT`, while preserving **useful** participant-bag coverage assurance (`session_fraction_useful_ge80_ci95[0] >= 0.85`), full finite availability (`>= 0.70`), minimum group size (`min_m_eff >= 9`), and worst-modality parity (`>= E19 - 0.02`)? `E25B_MILP_CAPPED_NESTED` is retained strictly as an exploratory FIT-frontier diagnostic comparator outside the confirmatory Holm family.
- **Primary Validity Estimand:** `session_fraction_useful_ge80` — probability that a new held-out participant achieves $\ge 80\%$ of declared eligible queries jointly covered by **finite, budget-feasible, prediction-time certified** capped intervals. `session_fraction_formal_ge80` is reported alongside separately and CANNOT substitute for `useful`.
- **Primary Efficiency Endpoint (P0-E / P0-G / Priority Two):** `width_ratio` over `PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")` with participant-cluster bootstrap (`BOOT = 1000`, `seed = 20261205`) and Holm-Bonferroni correction strictly over `M = 2` primary arms. `E25B_MILP_CAPPED_NESTED`, `isc_ratio`, and `subset_mean_width` are tracked strictly as exploratory diagnostics.

---

## 2. Exact `FIT` / `CAL` / `HELD` Data Isolation (P0-F)
1. **`FIT` (`train[split != 0]`):** All models (`DayPopulation(fit, cfg, DAY)`), residuals (`tau`, `tau_raw`, `c`), weights (`w_star`, `w_simple`), causal stopping threshold (`tau_stop`), declared budget (`W_fit`), and exact MILP/matched-budget coordinate caps (`b_j`) are fit strictly using `FIT`-only operational scales (`pop_s.scale`, `op_units = ones(J)`). Inner CV converts `pop_in.scale / pop_s.scale`, with **zero** access to outer `CAL` (`pop.scale`) or `HELD`.
2. **`CAL` (`train[split == 0]`):** Single-pass exact finite-sample rank calibration (`calibrate_capped_nested_bags_e25b`) with $\epsilon = 0.20, \delta = 0.10$. Zero hyperparameter or arm selection occurs on `CAL`.
3. **`HELD` (`outer == f`):** Evaluated once per outer fold; `report_units = pop_s.scale / pop.scale` is applied exclusively to project held operational predictions/widths onto `E19_INCUMBENT` (`pop.scale`) reporting units.

---

## 3. Exact Missingness Policies (`P0-D`) & Declared-Denominator Budget (`P0-G`)
- Separate prediction-time requested mask `req_mask`, prediction-time valid measurement/scale mask `meas_mask = np.isfinite(s) & (s > 0)`, and post-prediction finite target mask `obs_mask = np.isfinite(err)`.
- **Primary Missingness Policy (`observed_subset_explicit`):**
  - If `~req_mask.any()` (empty request) or `~(req_mask & obs_mask).any()` (all requested targets missing), query status is `EXCLUDED_UNKNOWN` (NEVER `0.0` score and NEVER vacuous `True` coverage); counts `excluded_empty_req` and `excluded_all_missing` are logged explicitly.
  - If `np.any(req_mask & ~meas_mask)` (zero, negative, NaN, or inf scale on any requested coordinate), query nonconformity score is `+\infty` (measurement limitation / infeasible, never `0.0`).
- **Secondary Audit Policy (`strict_complete_required`):** Requires `np.all(req_mask & meas_mask & obs_mask)` on every query; any missing target marks the query infeasible/uncovered (`+inf` / `False`).
- **Fixed-Declared-Denominator Operational Budget (`P0-G`):** With declared weights $\omega_j = 1/J$, every operational prediction satisfies:
  $$\sum_{j \in \text{req\_mask} \cap \text{meas\_mask}} 2 \omega_j h_j(q, x) \;\le\; 2 \sum_{j=1}^J \omega_j b_j \;\le\; W_{\text{fit}}$$
  invariantly across every coordinate subset mask (including `[1, 9]`). `subset_mean_width` and `missing_coord_weight_share` are logged separately.

---

## 4. Typed Saturation Contract & Combinatorial Bound (`P0-A`, `P0-B`, `P0-C`)
For exchangeable bag scores $T_1, \dots, T_m, T_{\text{new}} \in [0, C_{\max}] \cup \{+\infty\}$ with $k = \lceil (m + 1)(1 - \delta) \rceil$ and $F_{\text{cal}} = \#\{i \in \text{CAL} : T_i < +\infty\}$:
1. $m < 9$ ($k > m$): `cal_state = "REFUSED_INSUFFICIENT_M_EFF"`, `effective_threshold_tagged = "+inf"`, mandatory abstention.
2. $m \ge 9, F_{\text{cal}} = 0$: `cal_state = "REFUSED_ALL_INFEASIBLE_CAL"`, `effective_threshold_tagged = "+inf"`, mandatory abstention.
3. $m \ge 9, 1 \le F_{\text{cal}} < k$: `cal_state = "SATURATED_AT_CMAX"`, `effective_threshold_tagged = {"__physiotrust_saturated_finite__": True}` (extended ordered threshold $\infty_{\text{fin}}$ satisfying $r < \infty_{\text{fin}} < +\infty_{\text{infeasible}}$ for every finite score $r \in [0, +\infty)$, replacing legacy numeric `1.0` scalar tags; `max_finite_cal_score_diagnostic` logged separately, never conflated with $q$).
4. $m \ge 9, F_{\text{cal}} \ge k$: `cal_state = "FINITE_RANK_Q"`, `effective_threshold_tagged = T_{(k)}`.

**Theorem Bound:** Over exchangeable $(T_1,\dots,T_m,T_{\text{new}})$ with total finite count $F_{\text{all}}$ ($k \le m$):
$$\mathbb{P}\!\big(T_{\text{new}} \le Q \wedge T_{\text{new}} < +\infty \;\big|\; F_{\text{all}}\big) \;\ge\; \frac{\min(k, F_{\text{all}}) - \mathbf{1}\{F_{\text{all}} = 1\}}{m + 1}.$$
Unconditionally, $\mathbb{P}(T_{\text{new}} \le Q \wedge T_{\text{new}} < +\infty) \ge 1 - \delta - \mathbb{P}(T_{\text{new}} = +\infty)$. Empirical `CAL`-only plug-ins are flagged strictly as diagnostic, not conditional deployment guarantees.

---

## 5. Matched-Budget Arms & 6 Negative Controls
- **Primary Holm Arms (`M = 2`, Priority Two Non-MILP Family):** `E25B_SIMPLE_QUANTILE_CAPPED`, `LAGRANGIAN_CAPPED`.
- **Matched-Budget Reference & Diagnostic Comparators (identical `W_fit`):** `E19_INCUMBENT`, `B_SIMPLE_UNCAPPED`, `EQUAL_COORD_CAPPED`, `EQUAL_MOD_CAPPED`, `E25B_MILP_CAPPED_NESTED`, `SATURATION_MILP_CMAX`, `NC_INVERTED_CAPPED`.
- **Negative Controls (`6/6` required):**
  1. `NC_INVERTED_CAPPED` (matched-budget inverted tail weights inside capped family)
  2. `NC_CAUSAL_PERTURBATION` (`0.0` future-support/noise diff past `k_stop`)
  3. `NC_SMALL_M8_ABSTENTION` (`m_eff = 8` -> `REFUSED_INSUFFICIENT_M_EFF`, `+inf`)
  4. `NC_CAL_SELECTION_LEAKAGE` (`m_eff = 17` selection-bias proof + 2-policy Bonferroni `+inf`)
  5. `NC_FUTURE_MASK_INVARIANCE` (`0.0` operational width/cert diff under future `err` corruption)
  6. `NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE` (`0.0` diff across all `FIT` outputs when outer `CAL` is perturbed)

---

## 6. Pre-Mounted Revision 2 Amendment (UAC Priority Zero + Two + Three)
1. **PZ-1 Extended Saturation Threshold:** Replaced numeric `cmax_value = 1.0` (`{"__physiotrust_cmax__": 1.0}`) with `{"__physiotrust_saturated_finite__": True}` ($\infty_{\text{fin}}$) and canonical `score_covered_by_calibration(score, cal_res)` (`SATURATED_AT_CMAX` covers all finite scores $r \in [0, +\infty)$ including $r = 3.0 > 1.0$ and rejects $+\infty$/`NaN`; `score_e25b/2` rejects legacy numeric `__physiotrust_cmax__`).
2. **PZ-2 Canonical CAL & HELD Eligibility:** Unified via shared `classify_query_eligibility_e25b()`; under `observed_subset_explicit`, `EXCLUDED_EMPTY_REQ` and `EXCLUDED_ALL_MISSING` are classified before `meas_mask` checks on active `(req_mask & obs_mask)` coordinates so CAL and HELD never diverge.
3. **PZ-3 Operational Budget & Unit Separation:** Added `validate_caps_budget(caps_b, omega, budget_W)` enforcing `2 * sum(omega * caps_op) <= budget_W` and `op_declared_wid_q <= budget_W` strictly in operational units (`caps_budget_violation` recorded; `budget_limit` overwrite removed; `report_units` applied exclusively at retrospective reporting).
4. **Priority Two Holm Family:** Removed unconstrained `E25B_MILP_CAPPED_NESTED` from confirmatory `PRIMARY_HOLM_ARMS`; primary family is `("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")`, verified by `score_e25b/2`.
5. **Priority Three Product Layer:** `physiotrust/experiment_designer_api.py` (`IntelligentExperimentDesigner`) classifies requests strictly into the 7 evidence categories and refuses unconditional per-person certainty or unmounted acquisition improvement claims.
