# Section 10 Architecture & Proposal — E23-B: Selection-Safe Adaptive Hierarchical Assurance

**Status:** IMPLEMENTED & FROZEN (`physiotrust/FREEZE_E23B.md`, `physiotrust/campaign_e23b.py`, `physiotrust/score_e23b.py`, `CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc`).

---

## 1. Implemented Architecture (`physiotrust/campaign_e23b.py`)

`E23B_FIT_SELECTOR` executes **3-way participant-disjoint inner FIT CV selection** strictly inside `FIT` (`CAL` and `HELD` untouched, `0.0` leakage verified by `test_fit_only_3way_selector_zero_leakage`):
1. Split `FIT` by `participant_id` (`sm.folds(fit, 3, "e23b-inner-sel", seed)`) into `(fit_tr, fit_inner_cal, fit_inner_val)`.
2. On `fit_tr`, fit M18 predictors (`DayPopulation`), score scales $(\tau, \tau_{\text{raw}}, c)$, GCM Lagrangian weights $w_j^*$, uniform-quantile weights $w_j^{\text{simple}}$, and causal stopping threshold $\tau_{\text{stop}}$.
3. Calibrate inner thresholds $q_{\text{inner}}(\pi)$ once on `fit_inner_cal` (`epsilon=0.20, delta=0.10`) for $\Pi = \{\text{P0\_E19\_UNIFORM}, \text{P1\_B\_SIMPLE\_QUANTILE}, \text{P2\_C1\_LAGRANGIAN}, \text{P3\_C2\_ADAPTIVE}\}$, evaluate operational conformal width (`2 * q_inner * sigma * sc * units`) and empirical `inner_ge80` on `fit_inner_val`, and freeze one winning $\hat{\pi}_{\text{FIT}}$ before touching `CAL`.
4. Refit only $\hat{\pi}_{\text{FIT}}$ on full `FIT` and spend `CAL` **once** ($K_{\text{CAL}} = 1 \implies \min m_{\text{eff}} = 9$).
5. `E23B_USEFUL_CERT` wraps `E23B_FIT_SELECTOR` with a FIT-frozen per-query operational width cap $w_{\max}$, separating `ISSUED_USEFUL_CERT`, `INFEASIBLE_EXCEEDS_WMAX`, and `INSUFFICIENT_CAL_M_EFF`.

---

## 2. Corrected Section 10 Finite-Sample $m_{\text{eff}}$ Table

| Calibration / Selection Regime | Required $\min m_{\text{eff}}$ | `any-finite` `[29, 27, 30, 26]` | `complete-required` `[19, 21, 23, 17]` |
|---|---|---|---|
| **E23-B FIT-Only Selection + Single CAL Rank ($\delta=0.10$)** | **$9$** | **`4/4`** | **`4/4`** (`17 >= 9`) |
| **2-Policy CAL Bonferroni Rank ($\delta/2=0.05$)** | **$19$** | **`4/4`** | **`3/4`** (`17` fails $\implies +\infty$) |
| **3-Policy CAL Bonferroni Rank ($\delta/3=0.0333$)** | **$29$** | **`2/4`** (`29, 30` pass; `27, 26` fail) | **`0/4`** |
| **LTT Binomial ($r_0=0.10, 0$ errors, $\alpha=0.10$)** | **$22$** | **`4/4`** ($0.90^{26}=0.06461$) | **`1/4`** ($0.90^{17}=0.16677$) |
| **LTT Binomial ($r_0=0.10, 0$ errors, $\alpha=0.05$)** | **$29$** | **`2/4`** ($0.90^{29}=0.04710$) | **`0/4`** |
| **LTT Binomial ($r_0=0.10, 0$ errors, $\alpha=0.025$)** | **$36$** | **`0/4`** | **`0/4`** |

*(Prior draft erratum fixed: `[29,27,30,26]` passes `2/4` under 3-policy Bonferroni $\min m_{\text{eff}}=29$, not `3/4`; exact LTT zero-error floors are $22/29/36$.)*
