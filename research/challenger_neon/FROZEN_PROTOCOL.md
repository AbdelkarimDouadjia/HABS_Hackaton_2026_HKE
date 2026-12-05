# FREEZE E22: Tail-Equalized Lagrangian & Policy-Calibrated Adaptive Session-Fraction Assurance

**Frozen:** 2026-12-05 | **Branch:** `research/arena-neon-20261205` | **Device:** CPU (no GPU claim) | **Wall Budget:** 3,300 s

## 1. Operational Question & Population Parity

Can **FIT-only tail-equalized coordinate weighting** (`C1_LAGRANGIAN_TAIL_BOX`) and **FIT-only causal prefix stopping with end-to-end CAL calibration** (`C2_ADAPTIVE_TAIL_ASSURED`) reduce joint session-fraction interval width or interval score (ISC) by **at least 15%** (`ratio <= 0.85`) against `E19_INCUMBENT`, while preserving:

- **Population parity:** exact E16/E19 Day-2 held-out split (`K = 5` nominal support for fixed arms, `DAY = 2`, `J = 10` physiological targets across `EEG`, `ECG`, `EDA`, `Respiration`; mounted expectation `109` Day-2 sessions, `4,195` queries, query key `85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`).
- **Session-fraction target:** `epsilon = 0.20` (at least 80% of a session's finite queries jointly covered) at `delta = 0.10` (90% participant reliability via exact rational `Fraction` `session_fraction_quantile`, participant-deduplicated).
- **Zero leakage & zero eye/C1 access:** `cohort_filter` excludes Cohort 1 before outcome access; `raw/guard.py` enforces `eye_access_violations == 0`.

## 2. Candidate Arms

### 2.1 `E19_INCUMBENT`
- Fixed support budget `K = 5`, M18 point predictions & personal scale `sigma(rec, tau, tau_raw)` from FIT `DayPopulation`, uniform median normalizers `c_j` from FIT 2-fold cross-fit (`w_j = 1.0`).
- Joint max-score `S_i(q) = max_{j in finite} |e_{i,q,j}| / (sigma_{i,j} * c_j)` preserving `+inf` separately from `NaN`.
- CAL threshold `q_cal` via participant-deduplicated `session_fraction_quantile(epsilon=0.20, delta=0.10)`.

### 2.2 `C1_LAGRANGIAN_TAIL_BOX`
- Keeps M18 base predictions, `sigma`, `c_j`, and CAL participant-bag calibration **identical** to `E19_INCUMBENT` so the finite-sample exchangeability theorem holds identically.
- Uses **ONLY FIT 2-fold out-of-fold residuals** `r_{i,j} = |e_{i,j}| / sigma_{i,j}` and FIT scale medians `bar_sigma_j` (never `CAL` or `HELD`, never `units`) to solve the convex water-filling Lagrangian over empirical upper-tail quantiles `Q_j(1 - alpha_j)`:
  - Let `g_j(alpha) = bar_sigma_j * Q_j(1 - alpha)` on grid `alpha in [0.004, 0.060]` (`M = 113`, step `0.0005`).
  - Let `tilde_g_j(alpha)` be the Greatest Convex Minorant (lower convex hull) of `g_j` on `[0.004, 0.060]`.
  - Add strict-convexity / empirical-Bayes shrinkage penalty toward uniform `alpha_0 = 0.020`:
    `f_j(alpha) = tilde_g_j(alpha) + 0.5 * gamma_j * (alpha - 0.020)^2`, with `gamma_j > 0` scaled by `(50 / (n_j + 50))`.
  - Solve `min_{alpha in [0.004, 0.060]^J} sum_{j=1}^J f_j(alpha_j)` subject to `sum_{j=1}^J alpha_j = B = 0.020 * J` via exact dual bisection on `lambda`.
  - Compute raw tail-ratio adjustment `Q_j(1 - alpha_j^*) / c_j`, apply empirical-Bayes log-shrinkage toward `1.0` with reliability weight `rho_j = n_j / (n_j + 50)`, clip safely to `[0.05, 20.0]`, and geometric-mean normalize so `prod_j (w_j^*)^{1/J} = 1.0`.
  - **Degenerate/zero-residual safe fallback:** if a coordinate has `< 20` finite FIT OOF residuals, non-positive `bar_sigma_j`, or degenerate zero/constant upper tail (`Q_j(0.996) <= 1e-12`), set `alpha_j^* = 0.020` and `w_j^* = 1.0` cleanly.
- Effective coordinate scale is `c_j * w_j^*` in `joint_max_score` and half-width `q_cal_c1 * w_j^* * c_j * sigma_{i,j}`.

### 2.3 `C2_ADAPTIVE_TAIL_ASSURED`
- Uses **FIT-only** `w_j^*` AND **FIT-only** causal stopping threshold `tau_stop` (median FIT OOF uncertainty in FIT `pop_s.scale` units, never touching `CAL`, `HELD`, or `units`) for `k_stop in {3, ..., 10}`.
- **Strictly prefix-causal stopping (`decide_stop_prefix_e22`):** for `k = 3..10`, inspects ONLY support observations and prefix `sigma` for orders `<= k` (`sup_obs_prefix[:k]`, `sig_prefix[:k]`); stops at the smallest `k >= 3` with `>= 3` finite support rows and `mean(sig_prefix[k - 1]) <= tau_stop`, else `min(10, n_avail)`. Never inspects `k > k_stop` or held outcomes.
- Applied identically to every `CAL` session and every `HELD` session on common late queries (`order > 10`), then calibrates a **global `q_cal_adaptive`** end-to-end across `CAL` participant bags (`session_fraction_quantile(epsilon=0.20, delta=0.10)`) before evaluating on `HELD`.

## 3. Mandatory Negative Controls

1. **`NC_INVERTED_TAIL_WEIGHTS`:** Fixed `K = 5` using inverted tail weights `1 / w_j^*` instead of `w_j^*`, re-calibrated on `CAL` and evaluated on `HELD`. When tail heterogeneity exists (`w_j^* != 1`), `C1` must strictly outperform `NC_INVERTED_TAIL_WEIGHTS` on width or ISC to advance.
2. **`NC_CAUSAL_PERTURBATION`:** Adversarial prefix-invariance audit on `HELD` / synthetic sessions mutating support targets `y`, support covariates, and `sigma` strictly past `k_stop` (`k > k_stop`); requires `max |diff| == 0.0` on `k_stop`, `C2` point predictions, and `C2` half-widths.
3. **`NC_SMALL_M8_ABSTENTION`:** Slices `CAL` participant bags to `m_eff = 8` and verifies `session_fraction_quantile(epsilon=0.20, delta=0.10)` abstains with exact `+inf` (`is_infinite == True`, tagged `{"__physiotrust_unbounded__": "+inf"}`).

## 4. Advancement & Holm-Bonferroni Rules

- **Bootstrap configuration:** `BOOT = 1000`, `seed = 20261205`, paired **participant-cluster** bootstrap over held Day-2 participant IDs (shared resample indices across `E19_INCUMBENT`, `C1_LAGRANGIAN_TAIL_BOX`, `C2_ADAPTIVE_TAIL_ASSURED`, `NC_INVERTED_TAIL_WEIGHTS`).
- **Multiplicity control:** Holm-Bonferroni step-down over the **2 candidate arms** (`C1`, `C2`) at family-wise `alpha_FWER = 0.05` (`alpha_1 = 0.025`, `alpha_2 = 0.050`). For each arm, one-sided paired bootstrap `p`-value against `H_0: ratio >= 1.0` (`p_boot = (1 + #{b: ratio_b >= 1.0}) / (BOOT + 1)`) on the qualifying efficiency metric (`width_ratio` or `isc_ratio`, with within-arm Bonferroni factor `2` when testing `width OR isc`).
- **An arm ADVANCES iff ALL 6 conditions hold:**
  1. `session_fraction_ge80_rate` 95% CI lower bound `>= 0.85`
  2. `finite_availability >= 0.70`
  3. `min_m_eff >= 9` across all calibration folds
  4. `worst_modality_cov >= E19_INCUMBENT.worst_modality_cov - 0.02`
  5. `width_ratio <= 0.85` OR `isc_ratio <= 0.85` (>= 15% reduction vs `E19_INCUMBENT`) AND `p_holm < 0.05`
  6. All 3 negative controls pass (including `C1` beating `NC_INVERTED_TAIL_WEIGHTS` on width or ISC).

## 5. Exact Fallback Rules & Decision Taxonomy

- **Arm selection & fallback order:**
  - If both `C2` and `C1` pass all 6 advancement rules: select `C2_ADAPTIVE_TAIL_ASSURED` if `C2` achieves `<= C1` width or ISC (with `mean_usable_support <= 5.0` or lower ISC), otherwise select `C1_LAGRANGIAN_TAIL_BOX`.
  - If `C2` fails any gate (validity, usability, `min_m_eff`, worst-modality, or efficiency) -> fall back to `C1_LAGRANGIAN_TAIL_BOX` if `C1` passes all gates.
  - If both `C1` and `C2` fail advancement gates -> fall back to `E19_INCUMBENT`.
- **Scientific decisions (`score_e22.py`):**
  - `PROMOTE_TO_CHAMPION`: `mode == "organizer_mount"`, external `trusted_provenance` verified, `SHA256SUMS.txt` verified, parity (`109` sessions, `4,195` queries, `85c7cded...`) + `eye_access_violations == 0` + all 3 NCs pass, and winning arm (`C1` or `C2`) passes all advancement rules.
  - `PROVISIONALLY_STRONG_LOCAL_ONLY`: all technical gates, parity, all 3 NCs, and at least one advancing arm pass on `synthetic_fixture` (`allow_fixture=True`). Never promoted without verified mounted provenance.
  - `NEGATIVE_RESULT`: technical parity, `min_m_eff >= 9` for `E19_INCUMBENT`, and structural NCs (`NC_CAUSAL_PERTURBATION`, `NC_SMALL_M8_ABSTENTION`) pass, but neither `C1` nor `C2` meets advancement gates -> retain `E19_INCUMBENT`.
  - `NO_GO_TECHNICAL`: extraction incomplete, `eye_access_violations != 0`, query-key parity failure, `min_m_eff < 9` for `E19_INCUMBENT`, any negative-control failure (`NC_CAUSAL_PERTURBATION`, `NC_SMALL_M8_ABSTENTION`, or `NC_INVERTED` inversion check failure while claiming C1 gain), or uncalibrated `+inf` bypass.
- **Stop conditions:** query-key hash mismatch; Cohort 1 or eye access violation; `m_eff < 9` on primary calibration (abstain `+inf`, never repair).
