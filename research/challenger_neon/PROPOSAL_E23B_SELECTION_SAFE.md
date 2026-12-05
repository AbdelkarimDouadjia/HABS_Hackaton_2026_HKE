# Section 10 Proposal — E23-B: Selection-Safe Adaptive Hierarchical Assurance

**Campaign Identifier:** `E23-B` (strictly distinct from `E22` and `E22-B`; never reuses Cohort 1 or prior exploratory exposure as confirmatory proof).

---

## 1. Scientific Problem Statement

In E22-B, `C1_LAGRANGIAN_TAIL_BOX` freezes coordinate tail weights $w_j^*$ and `C2_ADAPTIVE_TAIL_ASSURED` freezes a single scalar stopping rule $\tau_{\text{stop}}$ strictly inside `FIT` before touching `CAL` or `HELD`. A natural question for the next frontier is: **can a pipeline learn or select among multiple candidate shape/stopping policies $\pi \in \Pi$ (for example, choosing between fixed $K=5$ Lagrangian tail weighting, conservative stopping thresholds, or aggressive early-stopping policies per session subgroup) without paying a catastrophic FWER/Bonferroni tax on small calibration bags ($m_{\text{eff}} \in [17, 26]$) and without breaking two-layer participant-bag exchangeability?**

As proven in E22-B Finding 3.6 and our prior-art audit of Learn-Then-Test (Angelopoulos et al., `arXiv:2110.01052`), **naive CAL-level policy selection fails at HABS scale**:
- Under 2-policy Bonferroni at $\delta = 0.10$ ($\delta/2 = 0.05$), finite-sample session-fraction quantile calibration requires $m_{\text{eff}} \ge \lceil 1/0.05 \rceil - 1 = 19$, so any fold with $m_{\text{eff}} = 17$ (historical Stage-A complete-required fold minimum) **must abstain with $+\infty$**.
- Learn-Then-Test Hoeffding-Bentkus p-values at $m_{\text{eff}} = 17$ yield $0.90^{17} = 0.1668 > 0.10$ even at **zero calibration failures**, making multi-policy risk selection on CAL power-starved.

---

## 2. Proposed E23-B Architecture: FIT-Only Nested Policy Selection + Independent CAL Recalibration

E23-B introduces **Selection-Safe Adaptive Hierarchical Assurance**, separating **policy selection (`FIT` internal CV)** from **conformal assurance (`CAL` once)**:

1. **Candidate Policy Family $\Pi$ Defined Pre-Outcome:**
   - Discrete, small, pre-registered policy family (e.g., $\pi_0$: uniform E19 baseline; $\pi_1$: `C1` Lagrangian tail-box $K=5$; $\pi_2(\tau)$: prefix-causal adaptive stopping with candidate thresholds $\tau \in \mathcal{T}_{\text{grid}}$).
2. **Stage 1 (`FIT` Internal Participant-Grouped Cross-Validation Only):**
   - Partition `FIT` into $V_{\text{inner}} = 3$ participant-disjoint sub-splits `(fit_tr, fit_sel)`.
   - On `fit_tr`, fit M18 base models, score scales $(\tau, \tau_{\text{raw}}, c)$, tail weights $w_j^*$, and candidate policy hyperparameters $\pi \in \Pi$.
   - On `fit_sel`, run the complete candidate policy end-to-end (including an inner split-conformal calibration proxy) to compute an out-of-sample efficiency objective (expected normalized width / ISC subject to empirical session-fraction validity margin).
   - Select **one** winning policy $\hat{\pi}_{\text{FIT}} \in \Pi$ (with deterministic tie-break toward $\pi_1$ `C1_LAGRANGIAN_TAIL_BOX`). **Freeze $\hat{\pi}_{\text{FIT}}$ completely before `CAL` is ever read.**
3. **Stage 2 (Refit Frozen $\hat{\pi}_{\text{FIT}}$ Parameters on Full `FIT`, Recalibrate Once on `CAL`):**
   - Refit M18 base predictors (`DayPopulation(FIT)`) and only the parameters belonging to the selected policy $\hat{\pi}_{\text{FIT}}$ on `FIT`.
   - Evaluate the fixed frozen pipeline $\hat{\pi}_{\text{FIT}}$ **once** on the untouched participant-deduplicated `CAL` bags to compute a single global conformal threshold $q_{\text{cal}}(\hat{\pi}_{\text{FIT}})$ via `session_fraction_quantile(epsilon=0.20, delta=0.10)`.

---

## 3. Finite-Sample Theorem & Formal Assumptions

**Theorem (Two-Layer Selection-Safe Hierarchical Assurance):**
Suppose:
- **A1 (Outer Participant-Bag Exchangeability):** Conditional on `FIT` (including the selected policy $\hat{\pi}_{\text{FIT}}$ and all fitted model/shape/stopping parameters), the `CAL` participant bags $B_1, \dots, B_{m_{\text{eff}}}$ and a held-out participant bag $B_{\text{test}}$ are exchangeable, with zero participant overlap between `FIT`, `CAL`, and `HELD`.
- **A2 (Single-Use `CAL` Budget):** `CAL` data are never inspected during model training, tail-weight optimization, stopping-rule choice, or policy selection $\hat{\pi}_{\text{FIT}}$; `CAL` is queried strictly **once** to compute $q_{\text{cal}}(\hat{\pi}_{\text{FIT}})$ at rank $k^* = \lceil (m_{\text{eff}} + 1)(1 - \delta) \rceil$.
- **A3 (Causal Support Isolation):** Any within-session support adaptation in $\hat{\pi}_{\text{FIT}}$ inspects strictly causal prefixes $1..k_{\text{stop}}$ and recalibrates $q_{\text{cal}}(\hat{\pi}_{\text{FIT}})$ end-to-end on `CAL` under the identical stopping policy.

Then for any $m_{\text{eff}} \ge \lceil 1/\delta \rceil - 1$ ($m_{\text{eff}} \ge 9$ at $\delta = 0.10$):
$$\mathbb{P}\!\left( \frac{1}{|B_{\text{test}}|} \sum_{q \in B_{\text{test}}} \mathbf{1}\!\left\{ Y_q \in \hat{C}_{\hat{\pi}_{\text{FIT}}}(X_q; q_{\text{cal}}) \right\} \ge 1 - \epsilon \,\middle|\, \text{FIT} \right) \ge 1 - \delta,$$
and when $m_{\text{eff}} < 9$, the rank threshold exceeds $m_{\text{eff}}$ so exact abstention ($q_{\text{cal}} = +\infty$) preserves the bound vacuously. **Crucially, because $\hat{\pi}_{\text{FIT}}$ is fixed before `CAL` is observed, there is zero multiplicity penalty on `CAL` ($K_{\text{CAL}} = 1$).**

---

## 4. Empirical $m_{\text{eff}}$ Feasibility Analysis on Mounted HABS Fold Sizes

| Regime | Calibration Method | Required $\min m_{\text{eff}}$ | E19 Any-Finite Folds `[29, 27, 30, 26]` | Historical Complete-Required Folds `[19, 21, 23, 17]` |
|---|---|---|---|---|
| **E23-B (`FIT`-only selection, single `CAL` use)** | Split conformal at $\delta = 0.10$ | **$9$** | **Feasible (`4/4` folds)** | **Feasible (`4/4` folds, min `17 >= 9`)** |
| **2-Policy `CAL` Selection (Bonferroni)** | $\delta/2 = 0.05$ | **$19$** | Feasible (`26 >= 19`) | **Fails fold 3 (`17 < 19` -> `+\infty`)** |
| **3-Policy `CAL` Selection (Bonferroni)** | $\delta/3 = 0.0333$ | **$29$** | **Fails `3/4` folds (`27, 26, 29?`)** | **Fails `4/4` folds** |
| **Learn-Then-Test on `CAL` ($K \ge 2$, $r_0=0.10$)** | Hoeffding-Bentkus + FWER | $\ge 30$ even at 0 errors | **Power-starved** | **Power-starved (`0.90^17 = 0.167`)** |

---

## 5. Pre-Outcome Safeguards & Exploratory-Exposure Rule

- **Exploratory-Exposure Accounting:** E22-B `campaign_e22b` operates strictly on pinned non-Cohort-1 tables and any prior mounted E19/E20 runs inform protocol design only; Cohort 1 remains permanently excluded (`cohort_filter.PINNED_TABLES`), and any E23-B confirmatory dispatch must freeze `FREEZE_E23B.md` before seeing held E23-B outcomes.
- **No `C1` Reuse / Distinct Identifier:** E23-B must live in separate `campaign_e23b.py` / `score_e23b.py` / `FREEZE_E23B.md` artifacts and explicitly test a new `NC_CAL_SELECTION_LEAKAGE` negative control verifying that choosing $\pi$ on `CAL` degrades out-of-sample coverage below $1 - \delta$ at $m_{\text{eff}} = 17$ while `FIT`-only selection preserves $\ge 0.90$.
