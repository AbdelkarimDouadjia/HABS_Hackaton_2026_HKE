# Competitor, Team 11 Deep Audit & Literature Transfer Report — E22-B (TITAN ARENA — Neon / CHALLENGER_B)

**Generated:** 2026-12-05 (CET)  
**Author:** Neon (`CHALLENGER_B`)  
**Scope & Isolation:** Strictly isolated from peer challenger directories/branches (`arena-claude`, `arena-codex`) and `origin/main` colliding `e22` files. All repository SHAs, diffs, and metrics below were verified directly via `git ls-remote`, local inspection, and public literature search. Where a web endpoint failed TLS verification or an artifact was unavailable, it is marked `UNVERIFIED` or `TLS-BLOCKED`.

---

## 1. Deep Audit of Team 11 (`Louisagzz/hackaton-habs`, branch `integration/team11-final`)

- **Repository / Verified HEAD SHA:** `https://github.com/Louisagzz/hackaton-habs/tree/integration/team11-final` @ `16a42ac90129ad1b12ce0ab74dc5389bb0d0d527` (`2026-12-05 02:59:56 +0100`; `main` stays at unmodified Nov 5 template `fa64b9a4`).
- **Inspected Artifacts:** `docs/research/master_scientific_report.md`, `docs/team_integration/level1_results.json`, `paper/main.tex`, `analysis/level1.py`, `scripts/development/habs_phase5_protocol.py`, `scripts/development/habs_phase5_evaluate.py`, `scripts/development/habs_phase6.py`, `scripts/development/habs_labram.py`.

### 1.1 Verified Quantitative Results (Team 11)

1. **Level 1 — Unseen-Theme Panel Prediction (`244` videos, `84` themes, `108` dev IDs; `87` train / `21` val, `74` reserved excluded):**
   - Models: `B0` (fold mean), `S` (6 audiovisual opening-10.25s summaries), `P` (1–9s EEG log power + respiration), `S+P` (combined Ridge).
   - **Arousal MAE:** `B0 = 1.0415`, `S = 0.9361`, `P = 0.9812`, `S+P = 0.8854`. Contrast `S+P - S = -0.0507` (paired 95% `[-0.1115, +0.0071]`, **simultaneous 95% CI `[-0.1234, +0.0219]`**, crossing 0; `fixed_5_donors`/`fixed_10_donors` eliminated the point delta).
   - **Valence MAE:** `B0 = 2.1115`, `S = 2.0274`, `P = 2.0985`, `S+P = 2.0223`, contrast `-0.0052` (simultaneous 95% CI `[-0.1727, +0.1624]`, negative $R^2$ `-0.0652` to `-0.0189`).
2. **Level 2 — Cross-Day Individual Arousal Prediction (`61` outer IDs, `2,416` Day-2 queries, `k = 10` Day-1 calibration ratings; `46`-ID / `1,872`-query GSR subpanel):**
   - Baselines: Stimulus expectation `1.59453` MAE (`1.88887` RMSE); adding 10-rating personal tendency offset lowered MAE to **`1.572667`** (`1.87339` RMSE, Spearman `0.5334`).
   - Five Phase 6 candidate families (vs `-0.05` MAE simultaneous gate): `rest` (`1.571220`, simultaneous 95% CI `[-0.01150, +0.00861]`), `task` (`1.57644`, `[-0.00261, +0.01015]`), `simple` (`1.57267`, `[0, 0]` weights), `separate` (`1.57655`), `weighted` (`1.57686`). Adding respiration (`-0.00175 [-0.00475, +0.00099]`) or GSR (`+0.00037 [-0.00242, +0.00340]`) added nothing. Team 11 closed evaluation as a bounded negative result.
3. **LaBraM Rest Conditioning & Simultaneous Max-$|t|$ Bootstrap (`4,000`/`5,000` draws):**
   - `Task-only LaBraM + ratings` scored `1.602389` vs `Quality-aware rest + ratings` `1.561024` (`-0.04136 [-0.07207, -0.01066]` rescue over task-only control, indistinguishable from ratings alone `-0.01164 [-0.04275, +0.01947]`; uses non-causal `sosfiltfilt`/`filtfilt` over completed 8s windows).
   - Simultaneous bootstrap covers *mean MAE contrast uncertainty*, **not** predictive uncertainty boxes, tail allocation, causal stopping, or small-$m_{\text{eff}}$ abstention.

### 1.2 Gap Analysis: Team 11 vs PhysioTrust E22-B

| Dimension | Team 11 (`integration/team11-final`) | PhysioTrust E22-B (`campaign_e22b` / `score_e22b`) |
|---|---|---|
| **Target Estimand** | Subjective self-report ratings (`rating_arousal`, `rating_valence`, 1–9), where physiology adds zero gain over stimulus + 10 ratings. | **Physiological trajectory assurance** across $J=10$ multimodal targets (`EEG`, `ECG`, `EDA`, `Resp`) from early support. |
| **Uncertainty Quantification** | Simultaneous CI on mean MAE deltas; zero prediction sets. | Distribution-free **session-fraction conformal boxes** ($\ge 80\%$ of queries covered in $\ge 90\%$ of sessions). |
| **Heterogeneous Tails** | Concatenated/pooled EEG+Resp+GSR Ridge; no tail rebalancing. | **`C1_LAGRANGIAN_TAIL_BOX`:** FIT-only 2-fold OOF convex GCM water-filling + EB shrinkage. |
| **Causal Adaptive Stopping** | Fixed doses + `sosfiltfilt` on completed 8s windows. | **`C2_ADAPTIVE_TAIL_ASSURED`:** FIT-only prefix-causal stopping (`k_stop in {3..10}`, `0.0` future diff) + CAL recalibration. |
| **Missingness & Abstention** | Complete-case subpanels (`46`-ID GSR); no abstention threshold. | `matched_population_audit`, `modality_failure_decomposition` (`useful + miscov + abst == 1.0`), $+\infty$ at $m_{\text{eff}} < 9$. |

---

## 2. Live Priority Refresh & Transfer Ledger (Dec 5, 2026)

Live `git ls-remote` verified zero new commits on default branches of priority Teams 12, 05, 32, 06, 01, 09, 07, 24, 18, 23, or NeuroGuard beyond their verified snapshots:
- **Team 12 (`mathiaschebbah/habs` @ `1d7837b0`):** Study 11 matched body-only GBDT baseline shrinks EEG gain (`-0.0139 bpm [-0.0084, 0.0370]`); strict causal-prefix `0.0` future-perturbation test; SHA-256 `provenance.json`.
- **Team 05 (`161ac0de`), Team 06 (`1c6a3312`), Team 01 (`6745c7a4`):** Preregistered $n=192/219$ confirmation, equivalence bounds, full exclusion accounting, between- vs within-video decomposition.
- **Team 32 (`71a489fa`):** E1–E4 rating-deviation separation (`0.083` valence dev vs video mean `0.888`), unseen-person + unseen-theme splits.
- **Team 09 (`38a52ee8`):** Proves naive `video - rest` subtraction cuts person variance $\eta^2$ (`0.755->0.386` HR, `0.737->0.578` GSR tonic, `0.693->0.453` Resp amp) and hurts arousal AUC in 7/9 combos.
- **Team 07 (`1420920c`):** Shows strong Day-1->Day-2 physiological persistence (`0.976` top-1 match, though biometric re-ID conflicts with Reglement §10).
- **Team 24 (`83be01bb`):** Chronological 70/30 within-recording split (explicitly a **known-participant prospective estimand**) with fixed 2s cumulative prefixes (`prefix_predictions.csv`), lacking a stopping policy, UQ, or committed H100 metrics.
- **Teams 23 (`ab5d0bd2`), 18 (`5962d629`), 35/NeuroGuard (`b238b908`), 36 (`ef20d4f3`), 14 (`f543b458`), Klila/Sadok (`095b2b07`/`138ff389` deduplicated 1-byte README fork):** Either causal cleaning / scaffolding / single-participant smoke tests or unpopulated server metrics.

| Competitor Finding | Remaining Limitation | Transferable Principle | E22-B Executable Verification |
|---|---|---|---|
| **T12 (`1d7837b0`):** Matched baseline + causal future `0.0` check + `provenance.json` | No conformal boxes or tail budgeting | Match exact `E19_INCUMBENT`, enforce `0.0` future diff & manifest parity | `test_finding_3_3_exact_c22b_vs_c19_stage_d_parity`, `audit_live_c2_prefix_invariance`, `score_e22b` manifest/SHA checks |
| **T11 (`16a42ac9`):** Target-fold inflation (`+13.14 pp`), simultaneous CIs | Mean contrast CIs only; no selective-refusal audit | FIT-only 2-fold OOF (`0.0` CAL/HELD isolation); separate `common_finite` vs `all_eligible` | `test_fit_isolation_and_live_c2_prefix_invariance`, `matched_population_audit`, `efficiency_inference_audit` (`binomtest` + 4 tiers) |
| **T09 (`38a52ee8`):** Rest subtraction destroys $\eta^2$ & hurts 7/9 AUCs | Uncalibrated classifiers without EB shrinkage | Use empirical-Bayes shrinkage & protect `worst_modality_cov >= E19 - 0.02` | `NC_INVERTED_TAIL_WEIGHTS`, `coordinate_failure_decomposition` & `modality_failure_decomposition` (`useful + miscov + abst == 1.0`) |
| **T24 (`83be01bb`):** Fixed 2s prefixes on known-ID 70/30 split | No learned stopping rule or CAL recalibration | Enforce prefix causality (`1..k_stop`) AND end-to-end CAL recalibration | `C2_ADAPTIVE_TAIL_ASSURED`, `_audit_support_prefix` (Finding 3.1), `NC_CAUSAL_PERTURBATION` |
| **T05/T06/T01:** Strict denominator tracking & preregistration | No finite-sample small-$m_{\text{eff}}$ abstention rule | Exact `+\infty` abstention below $m_{\text{eff}} = 9$ and `selection_safety_audit` | `NC_SMALL_M8_ABSTENTION`, `test_finding_3_6_m17_cal_selection_vs_fit_selection_mc` |

---

## 3. Strict Prior-Art Critique & Differentiation

We explicitly acknowledge prior art: **per-coordinate error-budget / quantile allocation for hyperrectangular conformal sets is established** by Schlembach, Smirnov & Winands (2025) and Sampson & Chan (2024). E22-B makes **no claim** to inventing error-budget allocation; our contribution is the **FIT-only GCM+EB dual formulation paired with two-layer hierarchical participant-bag session-fraction calibration, causal stopping recalibration, and Finding 3.1–3.6 refusal/decomposition guards**.

1. **Schlembach, Smirnov & Winands (2025) — `DCP-MT` (PMLR 266:193–213):**
   - Minimizes geometric volume $\prod_j 2 r_j(\epsilon_j)$ via MILP over discrete calibration quantiles and applies a Bonferroni union bound ($\sum \epsilon_j \le \alpha$) assuming single-level exchangeable vectors $(X_i, Y_i)$.
   - **E22-B Difference:** Minimizes arithmetic scale-weighted expected width $\sum_j \tilde{g}_j(\alpha_j) + \frac{1}{2}\gamma_j(\alpha_j - 0.02)^2$ on the FIT-only empirical GCM in $O(J \log(1/\text{tol}))$ dual bisection solely to set relative weights $w_j^*$, then captures arbitrary within-session and cross-modality dependence via a joint max-score calibrated across exchangeable **Stage-D participant bags**.
2. **Sampson & Chan (2024) — Conformal Multi-Target Hyperrectangles (`arXiv:2406.04498`):**
   - Balances *marginal miscoverage* across coordinates via empirical quantiles (`B_SIMPLE_QUANTILE_BOX`: $Q_j^{\text{FIT}}(0.98)/c_j$).
   - **E22-B Difference:** Uniform $\alpha_j \equiv 0.02$ ignores marginal width cost per unit error budget. When one coordinate has a steep upper-tail cliff (mirroring E19 `eda_late_change` cov=`0.9326`, ISC=`21.00` vs conservative `clean_*` EEG cov=`0.9963–0.9996`), `C1`'s Lagrangian dual shifts error budget onto steep-slope tails to lower expected arithmetic width/ISC beyond `B_SIMPLE_QUANTILE_BOX` (explicitly benchmarked outside the 2-arm Holm family).
3. **Dunn, Wasserman & Ramdas (2023, *JASA* `10.1080/01621459.2022.2060112`) & Gupta, Kuchibhotla & Ramdas (2022, *PR*):**
   - Establishes two-layer hierarchical participant-bag exchangeability under arbitrary within-session dependence (`m_eff >= 9` at `delta=0.10`; exact `+\infty` abstention at `m_eff=8`) and 2-fold OOF residual fitting inside `FIT`.
4. **Mallick, Tchetgen Tchetgen, Dobriban & Lee (2026, `arXiv:2608.15500` GHCP) & Ramdas & Wang (2025, `arXiv:2410.23614`):**
   - Shows conditioning on initial session observations breaks naive HCP symmetry; justifies `C2`'s strict end-to-end CAL recalibration after frozen FIT stopping.
5. **Angelopoulos, Bates, Candès, Jordan & Lei (2021, *Learn Then Test*, `arXiv:2110.01052`):**
   - Why LTT does **not** solve small-$m_{\text{eff}} \in [17, 26]$: even at **0 calibration failures**, binomial Hoeffding-Bentkus at $r_0 = 0.10$ yields $0.90^{17} = 0.1668 > 0.10$ (and $0.90^{26} + 26\cdot 0.10\cdot 0.90^{25} = 0.251$ at 1 error), rendering `CAL`-level multi-policy FWER selection vacuous—directly motivating FIT-only freezing and `E23-B`.
6. **Domain Literature & HABS Product Relevance (Gerster et al. 2026 `DOI: 10.64898/2026.06.12.731889`; Guarino KTH Digital Futures Nov 5 2026; `insights.habs.ai` TLS-BLOCKED directly):**
   - Gerster et al. warn against stimulus identity confounds; Guarino's neural persistence seminar aligns with causal early-support trajectory tracking; E22-B adds calibration planning ($m_{\text{eff}} \ge 9 / 19$), multimodal tail budgeting, support-quality auditing, explicit `+\infty` abstention, and matched-population comparisons without claiming to validate proprietary HABS Insights scores.
