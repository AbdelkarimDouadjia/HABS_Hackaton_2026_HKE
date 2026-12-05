# Negative Results, Failure Modes & Scope Boundaries — E22-B & E23-B (Neon / CHALLENGER_B)

## 1. Mandatory Negative Controls (4/4 Passed in E23-B; 3/3 in E22-B)

1. **`NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*`):** Inflated 60-BDF E23-B width to `537,317.49` (`3.58x` wider than `E19` `150,237.96`, `5.09x` wider than `C1` `105,570.50`).
2. **`NC_CAUSAL_PERTURBATION`:** Synthetic prefix & live held `DayPopulation` tests yielded exact `0.0` `pred_max_abs_diff` and `half_width_max_abs_diff` when mutating `k > k_stop`.
3. **`NC_SMALL_M8_ABSTENTION` ($m_{\text{eff}} = 8$):** Slicing Fold-0 CAL to 8 participants returned exact `+\infty` (`is_infinite = True`).
4. **`NC_CAL_SELECTION_LEAKAGE` ($m_{\text{eff}} = 17$):** Verified empirically (`250` MC trials) that post-hoc CAL selection drops coverage below FIT-only selection while 2-policy Bonferroni ($\delta=0.05$) returns exact `+\infty`, plus exact Section 10 math (`0.90^17=0.16677`, `0.90^26=0.06461`, `0.90^29=0.04710`, min $m = 22/29/36$).

## 2. E23-B Local BDF & 9-Regime Negative / Boundary Findings

- **E23-B 60-BDF Honest `NEGATIVE_RESULT` (`E23B_FIT_SELECTOR` & `E23B_USEFUL_CERT`):**
  - `E23B_FIT_SELECTOR` cut width by `93.04%` (`wid = 10,455.17`, `width_p_holm = 0.0020`), **but failed the `>= 0.85` 95% CI lower bound (`ci95 = [0.8167, 0.9667]`) at `N=60`**, so E23-B honestly scored `NEGATIVE_RESULT` with `selected_arm = E19_INCUMBENT`.
  - `E23B_USEFUL_CERT` with FIT-frozen `w_max` triggered `wmax_infeasibility_rate = 0.7500` (`useful_coverage = 0.2000` vs `formal_coverage = 0.9267`), blocking advancement cleanly on `finite_availability < 0.70` and `query_no_selective_refusal = False`.
- **MNAR Missingness Failure (`Measurement_related_missingness`):** When missingness increases with error magnitude, all 5 arms drop below `0.85` empirical `ge80` (`0.814–0.843`), proving exchangeability cannot protect against outcome-dependent sensor dropout.
- **`Tail_discontinuities` Trap:** `B_SIMPLE_QUANTILE_BOX` degraded width to `1.9547x` vs `E19` when a `3.2%` tail spike sat just past `0.98`, whereas `E23B_FIT_SELECTOR` switched to `P0_E19_UNIFORM` (`1.000x`).
- **E22-B `C2 -> C1` Fallback & `sample/` Boundary:** E22-B 60-BDF `C2` (`ci95[0]=0.8167 < 0.85`) fell back cleanly to `C1` (`PROVISIONALLY_STRONG_LOCAL_ONLY`); local `sample/` contains `161` Day-1 / `0` Day-2 recordings and cannot run Day-2 E22-B/E23-B.
