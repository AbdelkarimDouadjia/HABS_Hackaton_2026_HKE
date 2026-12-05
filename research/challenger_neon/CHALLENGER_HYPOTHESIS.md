# Challenger Hypothesis — E22 (Neon / CHALLENGER_B)

## 1. Diagnosed Weakness in `E19_INCUMBENT` (Mounted Run `47458157945`)

On the authorized mounted HABS Day-2 cohort (`109` sessions, `4,195` queries, query key `85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`), `E19_INCUMBENT` achieved finite-sample session-fraction validity (`session_fraction_ge80_rate = 0.9083`, 95% CI `[0.8532, 0.9541]`, `useful_and_covered = 0.9080`, `finite_availability = 1.0`), but paid a **`2.3187x` width ratio penalty vs Stage A cross-fitted marginal intervals (`CF`)**.

Root cause of the `2.3187x` inflation:
- E19 normalizes every coordinate `j in {1..10}` strictly by its **median** FIT standardized residual `c_j = median(|e_{i,j}| / sigma_{i,j})`, and takes the unweighted `max_j` across all 10 coordinates.
- Under heterogeneous residual tail heaviness—specifically heavy-tailed/skewed **EDA** (`eda_late_change` coverage `0.9326`, ISC `21.00`; `eda_rise` coverage `0.9420`) versus light-tailed/conservative **EEG** (`clean_*` coverage `0.9963–0.9996`)—the global `session_fraction_quantile` threshold `q_frac` is driven upward by EDA tail excursions and then inflates all light-tailed EEG/Respiration/ECG intervals symmetrically.

## 2. E22 Hypothesis & Candidate Mechanisms

### Arm `C1_LAGRANGIAN_TAIL_BOX` (FIT-Only Tail-Equalized Hyperrectangle)
- **Hypothesis:** Optimizing per-coordinate exceedance budgets `alpha_j in [0.004, 0.060]` on **FIT-only 2-fold out-of-fold residuals** (`|e_{i,j}| / sigma_{i,j}`, zero CAL/HELD leakage) via a convex water-filling Lagrangian—using the Greatest Convex Minorant (GCM) of `bar_sigma_j * Q_j(1 - alpha_j)` plus empirical-Bayes quadratic regularization and exact continuous dual bisection `sum_j alpha_j = B = 0.020 * J`—produces tail-equalized coordinate multipliers `w_j^*` (EB log-shrunk toward `1.0`, geometric-mean normalized, safe fallback `w_j^* = 1.0` on degenerate/zero-residual coordinates) that compress light-tailed coordinate over-inflation while protecting worst-modality coverage (`worst_modality_cov >= E19 - 0.02`).
- **Exact Validity Preservation:** M18 base predictions, personal scale `sigma`, median `c_j`, and Stage-D participant-deduplicated CAL bag calibration remain untouched, so the exact finite-sample exchangeability theorem holds identically to E19.

### Arm `C2_ADAPTIVE_TAIL_ASSURED` (Prefix-Causal Stopping + End-to-End CAL Calibration)
- **Hypothesis:** Combining FIT-only `w_j^*` with a FIT-only prefix-causal stopping threshold `tau_stop` (`k_stop in {3..10}`, inspecting strictly support observations and prefix `sigma` for orders `<= k`, never `k > k_stop` or held outcomes) and calibrating global `q_cal_adaptive` **end-to-end across CAL participant bags** (restoring exchangeable symmetry across CAL and HELD sessions) further improves interval width/ISC and reduces mean support consumption below `K = 5` on low-uncertainty sessions.

## 3. Falsification Controls & Exact Fallback Rules

1. **`NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*`):** Inverts the tail weights; must be strictly outperformed by `C1` on width or ISC whenever `w_j^* != 1`.
2. **`NC_CAUSAL_PERTURBATION`:** Mutates support `y`, covariates, and `sigma` strictly past `k_stop` on both synthetic and live held sessions; requires `max |diff| == 0.0` for `k_stop`, C2 predictions, and C2 half-widths.
3. **`NC_SMALL_M8_ABSTENTION`:** Slices CAL participant bags to `m_eff = 8`; requires exact `+inf` abstention (`is_infinite == True`).
4. **Holm-Bonferroni & Fallback:** Paired participant-cluster bootstrap (`BOOT = 1000`, `seed = 20261205`) across the 2 arms at `alpha_FWER = 0.05` (`CI LB >= 0.85`, `finite_availability >= 0.70`, `min_m_eff >= 9`, `worst_modality_cov >= E19 - 0.02`, `width_ratio <= 0.85` or `isc_ratio <= 0.85`, `p_holm < 0.05`). If `C2` fails any gate, fall back to `C1`; if both fail, retain `E19_INCUMBENT` (`NEGATIVE_RESULT`); if any technical/parity/NC gate fails, emit `NO_GO_TECHNICAL`.
