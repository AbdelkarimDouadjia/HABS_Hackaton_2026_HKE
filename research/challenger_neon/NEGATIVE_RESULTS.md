# Negative Results, Boundaries & Pre-Existing Caveats — E22-B (Neon / CHALLENGER_B)

## 1. Mandatory Negative Controls (All 3 Executed & Verified on E22-B)

1. **`NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*`):**
   - **60-BDF E2E (`seed=42`):** Width inflated to `375,582.40` (`width_ratio = 2.4999` vs `E19_INCUMBENT`, `3.32x` wider than `C1_LAGRANGIAN_TAIL_BOX` at `113,128.04`).
   - **Standalone Skewed-Cliff Benchmark (`seed=20261205`):** Width inflated to `4.3633` (`width_ratio = 1.2442` vs `E19` `3.5068`, `isc = 8.5440`, `1.1030x`).
2. **`NC_CAUSAL_PERTURBATION` (Prefix Invariance):**
   - Both synthetic prefix audit (`k_stop = 3`, `all_invariant = True`) and live `DayPopulation` held-session audit (`k_stop = 3`, `k_stop_diff = 0`, `pred_max_abs_diff = 0.0`, `half_width_max_abs_diff = 0.0`) passed with exact zero perturbation leakage past $k_{\text{stop}}$.
3. **`NC_SMALL_M8_ABSTENTION` ($m_{\text{eff}} = 8$):**
   - Slicing Fold-0 CAL participant bags to `8` participants produced exact unbounded abstention (`is_infinite = True`, `q_tagged = {"__physiotrust_unbounded__": "+inf"}`, `passed = True`), because $\lceil (8 + 1)(1 - 0.10) \rceil = 9 > 8$.

## 2. Observed Arm-Level Fallback & Regime Boundaries

- **`C2_ADAPTIVE_TAIL_ASSURED` -> `C1_LAGRANGIAN_TAIL_BOX` (60-BDF E2E):** In the 60-participant BDF run (`seed=42`), `C2` reduced usable support to `4.55 < 5.0` and lowered width to `99,405.42` (`ratio = 0.6617`, `p_arm_holm = 0.0040`), **but its 95% CI lower bound was `0.8167 < 0.85`** (`ge80 = 0.9000 [0.8167, 0.9667]`), triggering clean automatic fallback to `C1_LAGRANGIAN_TAIL_BOX` (`ci95 = [0.8667, 0.9833]`, `passed_all = True`).
- **`C1` vs `B_SIMPLE_QUANTILE_BOX` Regime Dependence (Section 6):**
  - Under **unclipped Gaussian synthetic BDF noise** (`seed=42`), `B_SIMPLE_QUANTILE_BOX` (`Q_j(0.98)/c_j`) achieved `0.1450x` vs `E19` (`C1_vs_B_SIMPLE = 5.1937x`) because no heavy-tail cliff exists near `0.98` while `C1` retains `gamma_reg` empirical-Bayes shrinkage toward uniform `0.02`.
  - Conversely, under a **steep `3.2%` tail cliff** (`seed=20261205`), `B_SIMPLE_QUANTILE_BOX` hits the cliff and blows up (`5.5458`, `1.5814x` vs `E19`), whereas `C1` shifts `alpha_eda -> 0.06` past the cliff (`3.2599`, **`0.5878x` vs `B_SIMPLE`**) — and on `seed=20261205`, `C1` achieves `0.9296x` vs `E19` (Tier 3 `< 15%` margin) while `C2` reaches `0.8302x [0.7420, 0.9254]` (Tier 2 insufficient precision for 15% margin).

## 3. Small-$m_{\text{eff}}$ Policy-Selection & Sample Boundaries

- **`m_eff = 17` Selection Limit (Finding 3.6):** Verified by `test_finding_3_6_m17_cal_selection_vs_fit_selection_mc` that 2-policy Bonferroni at `delta=0.05` abstains `+inf` when `m_eff = 17` and post-hoc CAL selection loses finite-sample validity; `selection_safety_audit` reports `two_policy_bonferroni_feasible_all_folds = false` (`min_m_eff = 15`) on the 60-BDF fixture.
- **`sample/` Local Dataset Boundary:** `C:/Users/pc/Desktop/Hackathon_Habs/HABS_Hackaton_2026_HKE/sample` contains `161` Day-1 / `0` Day-2 recordings and therefore cannot run E22-B's Day-2 held-out evaluation.
- **Pre-Existing Windows Environment Caveats (Non-E22B):** Historical `route_e19.patch` CRLF line endings and local HTTP proxy checks on `test_hardening_and_gateway` remain pre-existing environment caveats; E22-B `dispatch/route_e22b.patch` uses clean LF endings and passed isolated `GIT_INDEX_FILE` apply+revert against `origin/main` (`307d058c`).
