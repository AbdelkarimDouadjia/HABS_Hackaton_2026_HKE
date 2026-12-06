# Technical Defense Guide — PhysioTrust Neon (E25-B / CHALLENGER_B)

Mathematically rigorous jury Q&A defense covering `P0-A` through `P0-H`, the `E25-B` MILP vs. `E25B_SIMPLE_QUANTILE_CAPPED` result, exact `[min(k, F_all) - 1{F_all == 1}]/(m+1)` combinatorics, `E22-B` audit parity, and compute latency boundaries.

---

## 1. Defending `P0-A` through `P0-H` (Why `E25-B` Replaced `E24-B`)

- **Why build `E25-B` after `E24-B`?** An independent referee audit uncovered 8 subtle edge-case vulnerabilities (`P0-A`..`P0-H`) in `E24-B` (`53737fca`). Rather than patching over them silently, we preserved `E24-B` in `PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf`, fixed every single finding cleanly in `E25-B` (`e5906768`), and shipped executable witnesses for each:
  - **P0-A & P0-B (Typed Saturation vs. Finite Score Conflation):** `E24-B` emitted `q = max_cal_score = 0.50` alongside `saturated_at_cmax = True`. `E25-B` enforces strict `cal_state` in `{"FINITE_RANK_Q", "SATURATED_AT_CMAX", "REFUSED_ALL_INFEASIBLE_CAL", "REFUSED_INSUFFICIENT_M_EFF"}` and `effective_threshold_tagged = {"__physiotrust_cmax__": 1.0}`, keeping `max_finite_cal_score_diagnostic = 0.50` non-operational.
  - **P0-C (Exact `F_all = 1` Boundary):** `E24-B`'s `min(k, F)/(m+1)` overstated conditional coverage at `F_all = 1` (`1/12 > 0`). When `F_all = 1`, placing the lone finite bag in `T_new` leaves `F_cal = 0`, causing `CAL` to emit `REFUSED_ALL_INFEASIBLE_CAL` (`+inf`), so exact useful coverage is **`0 = (min(k, 1) - 1)/(m + 1)`** (verified across all `4,096` LOO configurations at `m=11, k=11`: `0` hits out of `144` splits).
  - **P0-D (Non-Vacuous Missingness):** `E24-B` returned score `0.0` on empty `req_mask` and all-`NaN` targets. `E25-B` separates `req_mask`, `meas_mask`, and `obs_mask`, emitting `EXCLUDED_EMPTY_REQ`, `EXCLUDED_ALL_MISSING`, `MEASUREMENT_INVALID_INF`, and tracking both `observed_subset_explicit` (primary) and `strict_complete_required` (`+inf` on any missing cell).
  - **P0-E (Useful CI LB Gating):** `E25-B` gates validity strictly on **`session_fraction_useful_ge80_ci95[0] >= 0.85`** and primary Holm efficiency on `width_ratio` across `("E25B_MILP_CAPPED_NESTED", "E25B_SIMPLE_QUANTILE_CAPPED")`.
  - **P0-F (Zero Outer-CAL Leakage):** `E24-B` passed outer `units = pop_s.scale / pop.scale` (where `pop` saw `fit + cal_`) into `FIT`, drifting `caps_b` by `6.0799` under CAL scaling (`*50 + 100`). `E25-B` enforces `op_units = ones(10)` everywhere inside `FIT` and `CAL`, verified live by `NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE` (**`max_abs_diff = 0.0`**).
  - **P0-G (Fixed-Declared-Denominator Budget):** With `omega_j = 1/10`, `sum_{j in active} 2 * omega_j * h_j <= W_fit` holds invariantly under any coordinate subset (`[1, 9]` witness at `W_fit=4.0`: `declared_wid = 0.8000 <= 4.0`, vs `E24-B` `nanmean = 4.0`).
  - **P0-H (Pure Aggregate E19 & PAC Refusal):** `evidence_engine_e25b.py` classifies `10` states, keeps Mounted E19 `47458157945` strictly free of synthetic inputs (`pac_certified = False`, `has_unexposed_validation = False`), and enforces `22 / 29 / 36` independent zero-failure PAC thresholds.

---

## 2. Defending Why `E25B_SIMPLE_QUANTILE_CAPPED` Beat `E25B_MILP_CAPPED_NESTED`

- **Question:** *"Your own HiGHS MILP achieved `18/18` feasible FIT bags and `0.01700x` held width (`2,553.73`). Why did it lose to `E25B_SIMPLE_QUANTILE_CAPPED` (`3,621.73`, `0.02411x`)?"*
- **Defense:** Unconstrained HiGHS MILP on `18–30` FIT bags concentrated **`99.90%`** of its Fold-0 declared budget into high-variance `EEG` coordinates and squeezed `EDA` (`4.63`) and `Respiration` (`3.85`) down to zero-slack FIT boundaries. Out of sample on `60` held Day-2 BDFs, small shifts in EDA/Respiration pushed held `useful_ge80` down to **`0.8667 [0.7667, 0.9333]`**, failing our prespecified `P0-E` gate (`CI LB 0.7667 < 0.85`). Putting `E25B_SIMPLE_QUANTILE_CAPPED` (from Sampson & Chan) inside the same `M = 2` Holm family automatically rejected the overfit MILP and promoted the genuinely valid champion (`useful_ge80 = 0.9167 [0.8500, 0.9833]`, `p_holm = 0.001998`, `-97.59%` width vs `E19`). Meanwhile, `NC_INVERTED_CAPPED` at the exact same `W_fit` collapsed to `useful_ge80 = 0.5833`.

---

## 3. Defending `E22-B` Fallback (`JOB A`) & Latency Claims

- **Question:** *"Did fallback `E22-B` (`840b5b6f`) suffer from `E24-B`'s `P0-F` outer-CAL leak or `P0-D` vacuous `True`?"*
- **Defense:** No — `E22B_P0_AUDIT.md` verified **`P0-F = PASS_EXACT_0.0`** (`C22B.fit_tail_and_stop_params` has zero access to `pop`, `cal_`, or `units`) and **`P0-D = PASS_WITH_DISCLOSURE`** (all-`NaN` session returns `n_queries = 0, sf_pass = NaN`, never `1.0`). Its honest caveat (`P0-E`) is uncapped `formal_ge80` gating, which equals `useful_ge80` (`0.9167`) whenever `finite_availability = 1.0`.
- **Question:** *"Is `0.447 ms` your total end-to-end runtime on raw EEG/ECG?"*
- **Defense:** **No — and we explicitly disclaim this (`LATENCY_BENCHMARK.md`).** `0.447 ms` median (`0.533 ms` p95) covers components `3..8` (scale prior, causal stopping, capped intervals, budget gate, feasibility `R`, 10-state classifier) for `J = 10` targets on `8` logical CPUs. Including `eb_support_rest_baseline` (`5.504 ms`) and `m18_population_baseline_predict_1q` (`337.335 ms`) yields **`343.287 ms`**, excluding raw BDF file decoding and the `10s` physiological sliding window (observation horizon, not compute).

---

## 4. Defending `T04`, `T07`, `T24` & Honest Boundaries

- **Team 04 Retraction:** We explicitly retracted our earlier `seq #98` missing-repo error for Team 04 and verified **`firdaouseloua/neurohackathon-2026`** IS Team 04 (`a57e6b57` / `0826f80e`), while `miakovlevv/habs-team06` is Team 06.
- **Team 07 Rejection of Re-ID:** `alexandre-martel/habs-EEG` (`f047cdfd`) achieved `97.12%` cross-day rank-1 biometric re-ID; Neon strictly rejects biometric re-ID objectives, transferring only source-bound `RESULTS.json -> figures -> paper` traceability.
- **Honest Boundaries:** (1) Mounted `E22-B`/`E25-B` are **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**; (2) MNAR dropout breaks exchangeability (`0.814–0.843`); (3) Official submission deadline was **Nov 30, 2026**, so Dec 4–6 work requires written organizer permission before claiming official competition eligibility.
