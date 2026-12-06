# Priority Zero Audit & Pre-Mounted Revision 2 Fixes (`E25-B`)

**Baseline Audited Commit:** `72e681f2fcdc126619ef61debf68ad4864719557` (inherited `E25-B` Rev 1 code from `e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6`)  
**Fixed Revision 2 Code Commit:** `CODE_E25B_R2_SHA = 983baa202e61bc25ee8db285bd15231fc97923d2`  
**Scorer Revision:** `score_e25b/2` (`PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")`)

---

## 1. Exact Summary of All 3 Priority Zero Defects & Pre-Mounted Rev 2 Resolutions

| ID | Verbatim Failure on `72e681f2` | Exact Pre-Mounted Revision 2 Fix (`983baa20`) | Post-Fix Verification |
|---|---|---|---|
| **PZ-1: Extended Saturation Threshold Mismatch** | On `cap = 2.0, residual_scale = 0.5, |err| = 1.5`: error satisfies `1.5 <= 2.0` (`err_le_cap = true`), yielding finite feasible score `R = 1.5 / 0.5 = 3.0`. Yet `calibrate_capped_nested_bags_e25b` emitted numeric `effective_threshold = 1.0` and `{"__physiotrust_cmax__": 1.0}`, so threshold comparison `score <= effective_threshold` (`3.0 <= 1.0`) returned **`false`**. | Replaced numeric `1.0` scalar with explicitly ordered extended threshold **`{"__physiotrust_saturated_finite__": True}`** ($\infty_{\text{fin}}$, ordered $r < \infty_{\text{fin}} < +\infty_{\text{infeasible}}$ for every finite $r \in [0, +\infty)$), `effective_threshold = None` when saturated, canonical **`score_covered_by_calibration(score, cal_res)`**, and `score_e25b/2` hard refusal of legacy `__physiotrust_cmax__` scalars. | `score_covered_by_calibration(3.0, sat)` = **`True`**, `(1e6, sat)` = **`True`**, `(+inf, sat)` = **`False`**; `exhaustive_loo_theorem_check(m=11)` passed `12/12` $F_{\text{all}}$ regimes (`F_all=1 -> 0.0`, ties, `score=3.0`, `k>m`); legacy `__physiotrust_cmax__` refused by `score_e25b/2`. |
| **PZ-2: CAL vs HELD Eligibility Divergence** | On an all-missing query (`err = [NaN]*10`, `obs_mask = False`) with invalid scale (`sig = [0.0]*10`): `compute_feasibility_scores_e25b` (CAL) checked `meas_mask` first and returned **`scores_raw = ["+inf"]` (`MEASUREMENT_INVALID_INF`, `n_eligible = 1`)**, whereas `_eval_arm_session_e25b` (HELD) returned **`eligible_obs_explicit = [False]` (`excluded_all_missing = [True]`)**. | Factored ONE shared helper **`classify_query_eligibility_e25b(req_mask, meas_mask, obs_mask, *, missing_policy=...)`** used identically by both `compute_feasibility_scores_e25b` (CAL) and `_eval_arm_session_e25b` (HELD). Under `observed_subset_explicit`, empty `req_mask` (`EXCLUDED_EMPTY_REQ`) and all-missing `(req_mask & obs_mask)` (`EXCLUDED_ALL_MISSING`) are excluded **before** checking `meas_mask` on active `(req_mask & obs_mask)` coordinates; under `strict_complete_required`, missing or invalid scale is `+inf` / `False` identically on both sides. | `test_pz2_cal_held_eligibility_parity` verified **exact parity** across all 5 combinations (empty `req`, PZ-2 all-missing + `sig=0`, observed + `sig[0]=0`, partial missing + `sig[0]=0`, valid finite) under both `observed_subset_explicit` and `strict_complete_required`. |
| **PZ-3: Budget Validation Overwrite & Unit Coupling** | With `budget_W = 2.0` and oversized `caps_b = [5.0]*10` (declared width `10.0 > 2.0`), line 1046 in `72e681f2` overwrote `budget_limit = 2 * sum(omega * caps_eval) = 10.0` and erroneously returned **`useful_cert = True`, `budget_infeasible = False`**. Furthermore, `caps_eval` coupled operational `caps_b` with reporting units. | Added explicit **`validate_caps_budget(caps_b, omega, budget_W)`** returning `(valid_caps, declared_caps_width)`. `_eval_arm_session_e25b` now keeps `hw_op`, `caps_op`, `op_declared_wid_q`, `validate_caps_budget`, and `budget_W` gating strictly in operational units, records **`caps_budget_violation`** (`score_e25b/2` requires `0` violations), and applies **`report_units`** strictly at retrospective width/ISC/MAE reporting time. | `test_pz3_independent_budget_and_report_units_separation` proved `caps=5.0, W=2.0` -> `caps_budget_violation = True, within_budget = False, useful_cert = False`; `caps=1.0, W=2.0` with `report_units = 3.0` stayed `within_budget = True` (`op_declared_wid_q = 2.0`) while reporting `wid_q = 6.0`. |

---

## 2. Verbatim Reproduction Output Captured on `72e681f2` Before Revision 2 Edits

Captured directly from `72e681f2fcdc126619ef61debf68ad4864719557` prior to any modification:

```json
{
  "commit": "72e681f2fcdc126619ef61debf68ad4864719557",
  "PZ1": {
    "err_0": 1.5,
    "sig_0": 0.5,
    "cap_0": 2.0,
    "err_le_cap": true,
    "score_R": 3.0,
    "cal_state": "SATURATED_AT_CMAX",
    "effective_threshold": 1.0,
    "effective_threshold_tagged": {
      "__physiotrust_cmax__": 1.0
    },
    "naive_score_le_effective_threshold": false
  },
  "PZ2": {
    "cal_scores_raw": ["+inf"],
    "cal_statuses": ["MEASUREMENT_INVALID_INF"],
    "cal_n_eligible": 1,
    "held_eligible_obs_explicit": [false],
    "held_excluded_all_missing": [true],
    "held_issued_cert": [false],
    "held_cal_insuff": [true]
  },
  "PZ3": {
    "budget_W": 2.0,
    "declared_caps_width": 10.0,
    "op_declared_wid_q": 10.0,
    "within_budget_not_explicitly_returned_useful_cert": true,
    "budget_infeasible": false
  }
}
```

---

## 3. Priority Two Non-MILP Holm Selection & Post-Fix Local `60+6` BDF Verification

- **Priority Two (`FREEZE_E25B.md` Revision 2, `score_e25b/2`):** Removed unconstrained `E25B_MILP_CAPPED_NESTED` from confirmatory hypothesis testing (`PRIMARY_HOLM_ARMS = ("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")`); `E25B_MILP_CAPPED_NESTED` remains tracked strictly inside `diagnostic_prior_art_comparisons` (`useful_ge80 = 0.8667 [0.7667, 0.9333]`, CI LB `0.7667 < 0.85`).
- **Unit & E2E Suite (`unittest physiotrust.tests.test_campaign_e25b -v`):** **`Ran 10 tests in 334.923s — OK`** (`exit 0`, including PZ-1, PZ-2, PZ-3, P0-A..H, Priority Three API, and fail-closed scorer adversarial refusals).
- **Local `60+6` BDF Revision 2 Run (`elapsed = 306.281s`, `score_e25b/2` exit `0`, synthetic verification ONLY):**
  - **`decision = PROVISIONALLY_STRONG_LOCAL_ONLY`**, **`selected_arm = LAGRANGIAN_CAPPED`** (`advancing_arms = ["E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED"]`, `problems = []`).
  - **`LAGRANGIAN_CAPPED`:** `useful_ge80 = 0.9167 [0.8500, 0.9833]`, `finite_availability = 1.0000`, `worst_modality_cov = 0.9500`, `wid = 3,601.87`, `width_ratio = 0.02397` (`CI = [0.01956, 0.03028]`, `width_p_holm = 0.001998`), `caps_budget_violations = 0`.
  - **`E25B_SIMPLE_QUANTILE_CAPPED`:** `useful_ge80 = 0.9167 [0.8500, 0.9833]`, `finite_availability = 1.0000`, `worst_modality_cov = 0.9567`, `wid = 3,621.73`, `width_ratio = 0.02411` (`CI = [0.01968, 0.03044]`, `width_p_holm = 0.001998`), `caps_budget_violations = 0`.
  - **`NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE`:** `max_abs_diff = 0.0`; all `6/6` NCs passed.
- **Mounted Queue Status:** **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**.
