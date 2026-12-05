# Negative Results, Boundaries & Pre-Existing Caveats — E22 (Neon / CHALLENGER_B)

## 1. Mandatory Negative Controls (All 3 Executed & Verified)

1. **`NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*`):**
   - **BDF E2E (`seed=42`, `60` Day-2 sessions):** Width inflated to `375,582.40` (`width_ratio = 2.4999` vs `E19_INCUMBENT`, `3.32x` wider than `C1_LAGRANGIAN_TAIL_BOX` at `113,128.04`).
   - **Heterogeneous Heavy-Tailed Benchmark (`seed=20261205`):** Width inflated to `141.0424` (`width_ratio = 7.3694` vs `E19`, `28.12x` wider than `C1` at `5.0164`); ISC inflated to `141.9310` (`isc_ratio = 7.0861`).
   - Confirms tail-weight orientation is non-arbitrary and directional: inverting $w_j^*$ destroys efficiency.
2. **`NC_CAUSAL_PERTURBATION` (Prefix Invariance):**
   - Mutating support targets, covariates, and $\sigma$ strictly past $k_{\text{stop}}$ ($k > k_{\text{stop}}$) plus held query targets yielded `k_stop_diff = 0`, `pred_max_abs_diff = 0.0`, `half_width_max_abs_diff = 0.0` across synthetic and live `DayPopulation` sessions.
3. **`NC_SMALL_M8_ABSTENTION` ($m_{\text{eff}} = 8$):**
   - Slicing CAL participant bags to `8` participants produced exact unbounded abstention (`is_infinite = True`, `q_tagged = {"__physiotrust_unbounded__": "+inf"}`), because $\lceil (8 + 1)(1 - 0.10) \rceil = 9 > 8$.

## 2. Observed Arm-Level Fallback (`C2_ADAPTIVE_TAIL_ASSURED` -> `C1_LAGRANGIAN_TAIL_BOX`)

- In the local 60-participant Day-1/Day-2 BDF run (`seed=42`), `C2_ADAPTIVE_TAIL_ASSURED` reduced mean support to `4.55` (`< 5.0`) and achieved a `33.83%` width/ISC reduction (`ratio = 0.6617`, `p_holm = 0.0040`), **but its 95% participant-cluster bootstrap CI lower bound was `0.8167 < 0.85`** (`session_fraction_ge80_rate = 0.9000`, `ci95 = [0.8167, 0.9667]`).
- Under `FREEZE_E22.md` §5, `C2` was **rejected** by the validity gate and the pipeline fell back cleanly to `C1_LAGRANGIAN_TAIL_BOX` (`ci95 = [0.8667, 0.9833]`, `passed_all = True`).

## 3. Degenerate / Homogeneous Residual Fallback

- Tested in `test_degenerate_and_zero_residual_safe_fallbacks`:
  - All-zero residual matrix `(100, 10)` -> `fallback_used = True`, `w_star = [1.0] * 10`, collapsing `C1` identically to `E19_INCUMBENT`.
  - Mixed partial degeneracy (2 coordinates all-zero / `NaN`, 8 active) -> active coordinates solved cleanly while degenerate coordinates remained pinned at uniform `alpha = 0.020` with finite positive `w_star`.

## 4. `sample/` Local Dataset Boundary

- Inspected `C:/Users/pc/Desktop/Hackathon_Habs/HABS_Hackaton_2026_HKE/sample`: `161` discoverable recordings, **`161` Day-1 / `0` Day-2**. Because E22 evaluates on the Day-2 E16/E19 held-out population, `sample/` cannot run E22 and is documented strictly as Day-1 only.

## 5. Pre-Existing Non-E22 Test Issues Observed During Independent Verification

Recorded transparently from `@e22-verifier` Phase 1 core suite execution (`65/67` passed; `0` failures in E19, E20, or E22):
1. `test_hardening_and_gateway` (`test_http_decide_endpoint`): local HTTP proxy interference in the Windows environment.
2. `test_empirical_closure_acceptance` (`test_L_process_py_dispatch_route_and_rollback`): pre-existing CRLF line-ending mismatch in historical `dispatch/route_e19.patch` (`dispatch/route_e22.patch` has clean LF endings and passed `GIT_INDEX_FILE` apply+rollback).
