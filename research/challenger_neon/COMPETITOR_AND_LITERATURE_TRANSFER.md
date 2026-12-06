# Competitor Audit, 8-Paper Prior-Art Matrix & Rubric Transfer — E22-B / E23-B (TITAN ARENA — Neon / CHALLENGER_B)

**Generated:** 2026-12-05 (CET) · **Isolation:** Strictly isolated from peer challenger branches/dirs (`arena-claude`, `arena-codex`) and `origin/main` colliding `e22` files. Direct HTTPS fetches to `https://habs.ai/` and `https://insights.habs.ai/` failed local TLS verification (`TLS-BLOCKED`); verified SHAs and public literature metadata only are cited.

---

## 1. Team 11 Deep Audit & Competitor Landscape

- **Team 11 (`Louisagzz/hackaton-habs`, `integration/team11-final` @ `16a42ac90129ad1b12ce0ab74dc5389bb0d0d527`):** Level 1 (`244` videos, `84` themes, `108` IDs): arousal MAE `0.9361 -> 0.8854` (`-0.0507`, simultaneous CI `[-0.1234, +0.0219]`); valence `2.0274 -> 2.0223` (`[-0.1727, +0.1624]`). Level 2 (`61` IDs, `2,416` queries): stimulus `1.59453`, 10-rating `1.572667` vs rest EEG `1.571220` (simultaneous CI `[-0.01150, +0.00861]`); LaBraM rest `1.561024` rescues task-only `1.602389` without beating ratings (`-0.01164 [-0.04275, +0.01947]`). Simultaneous max-$|t|$ bootstrap measures contrast uncertainty only — zero conformal sets, zero tail budgeting, zero causal stopping, zero small-$m_{\text{eff}}$ abstention.
- **Priority Competitors (`git ls-remote` Dec 5):** T12 (`1d7837b0`, matched GBDT baseline `-0.0139 bpm`, causal future `0.0` check, `provenance.json`), T05 (`161ac0de`), T32 (`71a489fa`), T06 (`1c6a3312`), T01 (`6745c7a4`), T09 (`38a52ee8`, rest subtraction cuts person $\eta^2$ `0.755->0.386` HR and hurts arousal in 7/9 combos), T07 (`1420920c`, `0.976` match rate re-ID conflict), T24 (`83be01bb`, chronological 70/30 known-participant estimand with fixed 2s prefixes and no stopping policy or UQ), plus T23 (`ab5d0bd2`), T18 (`5962d629`), NeuroGuard (`b238b908`), T36 (`ef20d4f3`), T14 (`f543b458`), and Klila/Sadok (`095b2b07`/`138ff389` 1-byte README mirror). Zero public teams implement hierarchical conformal session assurance.

---

## 2. Section 11 — 8-Paper Structured Mathematical Prior-Art Critique

| Paper | Exact Problem | Exact Theorem | Assumptions | Hold for HABS? | Implementation Principle | Strongest Comparator | Potential Failure Mode | Novel Contribution Relative to Paper |
|---|---|---|---|---|---|---|---|---|
| **1. Liang, Zhu & Barber (JASA 2026)** `10.1080/01621459.2026.2663588` / `arXiv:2408.07066` | Finite-sample conformal sets after data-dependent model selection without extra split | Permutation symmetry over $\{1,\dots,n+1\}$ test-augmented selection gives marginal coverage $\ge 1-\alpha$ | 1-layer exchangeability; symmetric selection over $(X_{n+1},y)$ for all $y$; feasible inversion | **Partial / breaks for adaptive acquisition:** $10$-D trajectory $y_{\text{session}}$ inversion infeasible; within-session $k=3..10$ non-exchangeable | Keep selection strictly on **FIT** (`E23B_FIT_SELECTOR`), leaving CAL untouched ($K_{\text{CAL}}=1$) | `E23B_FIT_SELECTOR` + CAL rank vs symmetric CAL selection | Coverage drop if symmetric selection applied across non-exchangeable streams | Continuous $J=10$ FIT-only 3-way selector preserving CAL unsplit at small $m_{\text{eff}}$ |
| **2. Angelopoulos (Phil. Trans. R. Soc. A 2026)** `10.1098/rsta.2025.0068` / `arXiv:2602.20151` | Conformal risk control for generic multidimensional / non-monotonic losses | Under exchangeability & $\beta$-algorithmic stability, test risk $\le$ empirical risk $+\Delta(\beta, n)$ | Exchangeability; bounded LOO algorithmic stability; bounded loss | **Too loose at $m_{\text{eff}}=17$–$26$:** LOO drop in 17 heavy-tailed bags spikes $\Delta(\beta, m_{\text{eff}})$ | Decompose non-monotonic selection to FIT; calibrate single monotone scalar $q_{\text{cal}}$ on CAL | FIT selector + monotone $q_{\text{cal}}$ vs stability-penalized CAL ERM | Vacuous stability bounds on $17$–$26$ heavy-tailed bags | Useful-assurance impossibility theorem & formal vs useful separation (`E23B_USEFUL_CERT`) |
| **3. Schlembach, Smirnov & Winands (`DCP-MT`, PMLR 266, 2025)** | Hyperrectangle error-budget allocation ($\sum \epsilon_m \le \alpha$) minimizing MILP log-volume | Row exchangeability + Bonferroni union bound gives joint coverage $\ge 1-\alpha$ | 1-layer row exchangeability; Bonferroni union bound; non-degenerate $\log r_m$ | **Fails on HABS:** within-session query dependence violates row exchangeability | Explicitly credit prior art; use FIT GCM+EB dual bisection for weights + Stage-D bag max-score | `C1_LAGRANGIAN_TAIL_BOX` vs `E19` and `B_SIMPLE` | Within-session correlation breaks validity; near-zero `c_j` distorts log-volume | Hierarchical participant-bag max-score + FIT GCM water-filling with EB shrinkage |
| **4. Sampson & Chan (2024)** `arXiv:2406.04498` (`CHR`/`QCHR`) | Balanced marginal miscoverage across multi-target hyperrectangles via calibration split | Split calibration (subset 1 scales, subset 2 max-score) gives finite-sample joint coverage & asymptotic marginal balance | 1-layer exchangeability; split calibration reduces $n_{\text{cal}}$ | **Approximated only:** our `B_SIMPLE` (`Q_j(0.98)/c_j` on FIT) **only approximates** split-CAL `CHR`/`QCHR` | Keep `B_SIMPLE_QUANTILE_BOX` outside primary Holm family as diagnostic comparator | `C1` / `E23B_FIT_SELECTOR` vs `B_SIMPLE_QUANTILE_BOX` | Ignores tail elasticity; near-zero ECG scales (`c_4, c_5 \sim 10^{-4}`) cause max-score spikes | Empirically separates `B_SIMPLE` near-zero scale collapse (`0.145x`) from GCM tail slope optimization |
| **5. Lee, Barber & Willett (2023)** `arXiv:2306.06342` (`HCP`) | Distribution-free sets for hierarchical multi-level grouped data | Outer group exchangeability yields marginal coverage $\ge 1-\alpha$ via group CDF / subsampling | Group exchangeability; no peeking at initial test-group data (Mallick et al. 2026 GHCP) | **Outer bags hold; inner queries dependent:** adaptive $k_{\text{stop}}$ peeks unless recalibrated end-to-end | Deduplicate per participant; evaluate frozen FIT stopping inside every CAL bag (`session_fraction_quantile`) | Stage-D bag calibration (`C1`, `C2`, `E23B`) vs pooled-query Stage A/B | Breaking symmetry via test-prefix peeking or duplicate participant bags | Operationalizes causal prefix adaptation inside hierarchical session-fraction assurance |
| **6. Bates et al. (2021)** `arXiv:2101.02703` (`RCPS`) | High-probability $(\alpha, \delta)$ PAC calibration-conditional risk bound | Concentration UCB $U^+(\hat{\lambda}) \le \alpha$ guarantees $\mathbb{P}_{\text{cal}}(R(\hat{\lambda}) \le \alpha) \ge 1-\delta$ | i.i.d. calibration units; strict monotonicity; large $n$ | **Vacuous at $m_{\text{eff}}=17$–$26$:** PAC concentration requires $22$–$36+$ zero-error bags | Distinguish marginal bag exchangeability (`m_eff >= 9`) from PAC `RCPS` in `selection_safety_audit` | Marginal `session_fraction_quantile` vs PAC UCB | Claiming PAC $(\alpha, \delta)$ from a marginal conformal rank | Maps exact feasibility boundary between marginal rank (`9`/`19`) and PAC concentration (`22`/`29`/`36`) |
| **7. Angelopoulos et al. (ICLR 2024)** `arXiv:2208.02814` (`CRC`) | Expectation control of any bounded monotone loss via scalar threshold | Exchangeable non-increasing $L_i(\lambda)$ with $L_i(\lambda_{\max}) \le \alpha$ achieves $\mathbb{E}[L_{n+1}] \le \alpha$ | Exchangeability; strict monotonicity; boundary achievability | **Fails under upper width caps:** `useful_coverage` drops to `0` above $w_{\max}$ and at $+\infty$ | Restrict monotone quantile rank to formal miscoverage; enforce `useful <= finite` & `matched_population_audit` | Monotone formal `q_cal` vs width-capped useful objective | Equating `+inf` abstention with useful coverage (selective refusal trap) | Formal non-monotonicity counterexample & 3-part conservation decomposition (`== 1.0`) |
| **8. Angelopoulos et al. (AoAS 2025)** `doi:10.1214/24-aoas1998` / `arXiv:2110.01052` (`LTT`) | Multi-parameter/non-monotone risk control via FWER multiple hypothesis testing | Valid binomial/HB p-values + FWER $\mathcal{A}$ guarantee $\mathbb{P}(\exists \lambda \in \hat{\Lambda}: R(\lambda)>\alpha)\le\delta$ | Independent calibration units; FWER tax over $|\Lambda|$ | **Power-starved at HABS $m_{\text{eff}}$:** $0.90^{17}=0.16677$, min $m=22/29/36$ for $\alpha=0.10/0.05/0.025$ | Never select on CAL at $m_{\text{eff}} \in [17, 30]$; freeze $\hat{\pi}_{\text{FIT}}$ in FIT (`E23B_FIT_SELECTOR`) | FIT-only selection vs CAL-level LTT FWER search | $0/4$ valid folds on `[19,21,23,17]` at $\alpha=0.05/0.025$ even with 0 errors | Exact HABS fold-size power proof motivating FIT-only selection + single-pass CAL rank |

---

## 3. Section 16 — Guarino / Gerster Alignment & HABS Operational Decisions

- **Guarino (KTH Digital Futures Nov 5 2026) & Gerster et al. (2026, `doi:10.64898/2026.06.12.731889`):** Neural persistence supports within-session causal trajectory adaptation (`C2` prefix `1..k_stop`), while Gerster et al.'s stimulus-confound finding motivates participant-held evaluation and honest reporting (`E19` `eda_late_change cov=0.9326/isc=21.00` vs `clean_* EEG cov=0.9963–0.9996`).
- **4 Operational Decisions (without claiming to validate proprietary HABS cognitive scores):** (1) Cohort sizing & deterministic `+\infty` abstention (`m_eff >= 9/19`, `22/29/36` for LTT); (2) Multimodal tail rebalancing protecting worst-modality coverage (`>= E19 - 0.02`); (3) Causal prefix stopping (`0.0` future diff + `C2->C1` fallback); (4) Strict separation of natural missingness, `INFEASIBLE_EXCEEDS_WMAX`, `INSUFFICIENT_CAL_M_EFF`, and `query_level_matched_audit`.

---

## 4. Section 17 — Judging Rubric-to-Evidence Matrix (`Règlement Art. 6` & `35%/25%/25%/15%` Guidelines)

| Official Criterion | PhysioTrust Evidence (`E22`, `E22-B`, `E23-B`) | Status & Boundaries |
|---|---|---|
| **Method & Evidence (35%)** | Stage-D bag calibration, FIT GCM+EB `C1`, causal `C2`, 3-way FIT selector `E23B_FIT_SELECTOR`, `E23B_USEFUL_CERT`, `B_SIMPLE` prior-art arm, 4 NCs, `BOOT=1000` + `binomtest`, 9-regime simulation | Verified on synthetic BDFs (`E22`, `E22-B`, `E23-B`) & E19/E20 mounted baselines (`47458157945`, `47460183328`); mounted E22-B/E23-B `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER` |
| **Insight & Learning (25%)** | Non-monotonicity & impossibility theorems, exact LTT math (`22/29/36`), `B_SIMPLE` `0.145x` root-cause counterfactuals, `C2->C1` local fallback, 9-regime honest failure modes, Team 11 / Gerster audit | Complete & reproducible; no cherry-picking |
| **Reproducibility & Communication (25%)** | Frozen specs (`FREEZE_E22B.md`, `FREEZE_E23B.md`), `code_manifest()`, `SHA256SUMS.txt`, strict scorers (`score_e22b/1`, `score_e23b/1`), `GIT_INDEX_FILE` overlay+rollback on `8d4fc692`, repo-only `REPRODUCTION.md`, `evidence_engine_demo.py` | Verified clean (`0` collisions, `0` leaks) |
| **Research Question & Scope (15%)** | Explicit `non-C1` / eye-free boundaries (`eye_access_violations=0`), `sample/` Day-1 limit (`0` Day-2), aggregate vs per-query E19 parity distinction, valid negative-result contracts | Strictly enforced in code and scorers |

---

## Section 19 — 11-Paper Strict Prior-Art Matrix (`E24-B` Expansion, `2026-12-06`)

Every paper below was verified via bibliographic metadata / arXiv / DOI / PMLR / Springer / JASA / JRSS-B records and mapped across all **10 audit dimensions** against `E24-B` (`CODE_E24B_SHA = 53737fcae09b736747c37df9fe64546027060953`, `FREEZE_E24B.md`):

### 19.1 Liang, Zhu & Barber (JASA 2026) — `doi:10.1080/01621459.2026.2663588` / [`arXiv:2408.07066`](https://arxiv.org/abs/2408.07066)
- **Verified status & mathematical result:** Proves minimum-width selection across $M$ candidates on `CAL` inflates worst-case miscoverage by $\mathcal{O}(\sqrt{(\log M)/n})$ unless corrected (`ModSel-CP`), whereas isolating selection inside `FIT` preserves exact finite-sample $1-\alpha$ coverage.
- **Assumptions & participant hierarchy:** Exchangeable `(X_i, Y_i)` and finite $M$; applies directly to participant-bag selection at small fold sizes ($m_{\text{eff}} = 15$–$60$).
- **Strongest comparator & overlap:** `ModSel-CP` vs `E24B_FIT_SELECTOR_CAPPED` (`FIT`-isolated CV + unsplit `CAL` rank); directly motivates `NC_CAL_SELECTION_LEAKAGE`.
- **Original contribution, improvement & falsification:** Disqualifies `+\infty`-infeasible candidates inside inner `FIT` (`genuinely_infinite_scores`, P0 `6.5`; triggered on Folds `0, 2, 3`, falling back to `P2_C1_CAPPED`). `NC_CAL_SELECTION_LEAKAGE` confirms `post_hoc_cal_selection_coverage = 0.936 < fit_only = 0.960` at $m_{\text{eff}} = 17$.

### 19.2 Angelopoulos (Phil. Trans. R. Soc. A 2026) — `doi:10.1098/rsta.2025.0068` / [`arXiv:2602.20151`](https://arxiv.org/abs/2602.20151)
- **Verified status & mathematical result:** Synthesizes finite-sample conformal foundations, weighted scores, risk control, and conditional distribution-free impossibility.
- **Assumptions & participant hierarchy:** Exchangeability and pre-specified scores; justifies marginal participant-bag guarantees paired with `FIT`-frozen heteroscedastic normalization.
- **Strongest comparator & overlap:** Split weighted conformal vs unweighted `E19_INCUMBENT`; overlaps with general weighted score taxonomy.
- **Original contribution, improvement & falsification:** Compresses non-exchangeable intra-session streams into one causal scalar bag score $T_i$ with dual participant-balanced and query-pooled reporting (`P0 6.2`: `wid_participant_balanced = 5.0` vs `wid_query_pooled = 7.0`).

### 19.3 InfoSP / InfoSCOP — Gazin, Heller, Marandon & Roquain (JRSS-B 2025) — [`arXiv:2403.12295`](https://arxiv.org/abs/2403.12295)
- **Verified status & mathematical result:** Constructs selection-adjusted conformal sets (`InfoSP`/`InfoSCOP`) controlling **False Coverage Rate (FCR)** $\mathbb{E}[|\mathcal{S}\cap\{Y\notin C\}|/(|\mathcal{S}|\vee 1)] \le \alpha$ over selected informative sets $\mathcal{S}$.
- **Assumptions & participant hierarchy:** Joint exchangeability and monotone selection stability; contrasts sharply with width-capped HABS bags where selective refusal hides empty/unusable coverage.
- **Strongest comparator & overlap:** `InfoSCOP` conditional FCR vs `E24B_CAPPED_NESTED` **unconditional useful coverage** $\ge 1 - \delta - \mathbb{P}(T_{\text{new}} = +\infty)$.
- **Original contribution, improvement & falsification:** Dual `matched_population_audit` + `query_level_matched_audit` (`P0 6.6`) catches selective refusal: `E24B_DISCARD_CAP` fails (`selective_refusal_flag = True`, `useful_ge80 = 0.4500`, `valid_clusters = 30/60`) while `E24B_CAPPED_NESTED` holds `useful_ge80 = 0.9167` with `finite_avail = 1.0000`.

### 19.4 Gao, Shan, Srinivas & Vijayaraghavan (ICML 2025, PMLR 267) — [`arXiv:2502.16658`](https://arxiv.org/abs/2502.16658)
- **Verified status & mathematical result:** Proves distribution-free unrestricted volume optimality is impossible in finite samples, while bounded-VC structured families $\mathcal{C}$ achieve restricted volume optimality (Conformalized Dynamic Programming).
- **Assumptions & participant hierarchy:** Exchangeable data and finite VC dimension $d_{\text{VC}}(\mathcal{C}) < \infty$; explains why calibrating $d$-dimensional per-coordinate parameters directly on `CAL` overfits at $m_{\text{eff}} = 15$–$60$.
- **Strongest comparator & overlap:** Structured VC-bounded calibration vs `E24B_CAPPED_NESTED` (`1`-parameter capped nested family $\min(q s_j u_j, b_j)$ over `FIT`-frozen `(w_j^*, b_j)`).
- **Original contribution, improvement & falsification:** Extends bounded-VC restriction to multi-coordinate capped hyperrectangles under participant-bag feasibility caps (`width_ratio = 0.02344` vs `E19` with zero `CAL` overfitting).

### 19.5 Schlembach, Smirnov & Winands (`DCP-MT`, COPA 2025, PMLR 266:193–213)
- **Verified status & mathematical result:** Extends distributional conformal prediction via conditional CDF ranks to complete multi-target continuous regression in $\mathbb{R}^d$.
- **Assumptions & participant hierarchy:** Exchangeable complete $\mathbb{R}^d$ vectors; lacks variable-length participant bags, prediction-time modality missingness (`req_mask`), and hard width caps `b_j`.
- **Strongest comparator & overlap:** `DCP-MT` joint conditional CDF vs `E24B_CAPPED_NESTED` (`req_mask`-gated Lagrangian tail normalization).
- **Original contribution, improvement & falsification:** Handles partial coordinate observability (`req_mask`) + hard caps natively via positive finite `s_j(x) * u_j` (`P0 6.1` + `P0 6.4`), preserving availability where joint-CDF methods require complete-case dropping.

### 19.6 Sampson & Chan (Stat. Anal. Data Min. 2024) — [`arXiv:2406.04498`](https://arxiv.org/abs/2406.04498)
- **Verified status & mathematical result:** Minimizes axis-aligned conformal hyperrectangle width/volume over $\max_j |y_j - \hat{y}_j| / w_j$ via MILP or split heuristics.
- **Assumptions & participant hierarchy:** Exchangeable complete vectors; calibrating weights in `CAL` invalidates coverage unless split or rank-corrected.
- **Strongest comparator & overlap:** Sampson & Chan MILP / `B_SIMPLE_QUANTILE_BOX` vs `C1` Lagrangian KKT water-filling / `E24B_CAPPED_NESTED`.
- **Original contribution, improvement & falsification:** Discloses convex 2-fold OOF `FIT` KKT tail matching (vs MILP) and slashes width **`64.11%`** below `B_SIMPLE` on 60 BDFs (`ratio = 0.3589`, `CI = [0.2945, 0.4504]`, `p_raw = 0.000999`).

### 19.7 Lee, Barber & Willett (ACM/IMS J. Data Sci. 2024) — [`arXiv:2306.06342`](https://arxiv.org/abs/2306.06342)
- **Verified status & mathematical result:** Proves cluster-weighted / subsampled hierarchical conformal guarantees marginal expectation across exchangeable clusters with heterogeneous sizes $n_i$.
- **Assumptions & participant hierarchy:** Exchangeable outer participants; guarantees random-query marginal expectation rather than individual participant bag quantile reliability $\mathbb{P}(\text{bag error} \le 0.20) \ge 1-\delta$.
- **Strongest comparator & overlap:** Cluster-weighted split conformal vs `E24-B` bag quantile $T_i$ with dual `wid_participant_balanced` / `wid_query_pooled` audit (`P0 6.2`).
- **Original contribution, improvement & falsification:** Proves the exact conditional saturation law $\ge \min(k, F)/(m+1)$ for hierarchical bags with bounded caps `b_j` (`0.8590 >= 0.8200` on `Uniform[0, L]` MC).

### 19.8 Bates, Angelopoulos, Lei, Malik & Jordan (`RCPS`, JACM 2021) — [`arXiv:2101.02703`](https://arxiv.org/abs/2101.02703)
- **Verified status & mathematical result:** Guarantees $(\alpha, \delta)$-PAC conditional-on-`CAL` risk via finite-sample UCBs (`Clopper-Pearson`/`Hoeffding-Bentkus`).
- **Assumptions & participant hierarchy:** Monotone loss and i.i.d. `CAL`; at fold sizes $m_{\text{eff}} = 15$–$26$, PAC requires $m \ge 22$ zero-error bags whereas marginal rank holds at $m_{\text{eff}} \ge 9$.
- **Strongest comparator & overlap:** RCPS UCB vs exact marginal rank $k = \lceil (m+1)(1-\delta) \rceil$ + explicit `evidence_engine_neon.py` gap reporting (`ACQUISITION_RECOMMENDED`).
- **Original contribution, improvement & falsification:** Enforces deterministic `+inf` abstention at $m_{\text{eff}} = 8$ (`NC_SMALL_M8_ABSTENTION` `is_infinite = True`, `passed = True`) and surfaces the exact marginal-vs-PAC sample-size ledger.

### 19.9 Angelopoulos, Bates, Fisch, Lei & Schuster (`CRC`, ICLR 2024) — [`arXiv:2208.02814`](https://arxiv.org/abs/2208.02814)
- **Verified status & mathematical result:** Proves expected bounded monotone loss control $\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$ when $L_i(\lambda_{\max}) \le \alpha$ holds almost surely.
- **Assumptions & participant hierarchy:** Exchangeability and boundary feasibility $L_i(\lambda_{\max}) \le \alpha$; **violated under coordinate width caps $b_j$** because bags with $u_e > b_j$ keep $L_i(C_{\max}) = 1 > \delta$ (`T_i = +inf`).
- **Strongest comparator & overlap:** Standard CRC assuming $L_i(\lambda_{\max}) = 0$ vs **E24-B Saturation-Aware Capped Calibration** ($Q = C_{\max}$ when $1 \le F < k$).
- **Original contribution, improvement & falsification:** Proves **Violation-Aware CRC**: $\ge 1-\delta-\mathbb{P}(T_{\text{new}}=+\infty)$ unconditionally and $\ge \min(k,F)/(m+1)$ conditionally (`w_max = 6.0` sweep: `E24B_DISCARD_CAP = 0.0000` vs `E24B_CAPPED_NESTED = 0.8329`).

### 19.10 Angelopoulos, Bates, Candès, Jordan & Lei (`LTT`, Ann. Appl. Stat. 2025, 19(2):1641–1662) — `doi:10.1214/24-aoas1998` / [`arXiv:2110.01052`](https://arxiv.org/abs/2110.01052)
- **Verified status & mathematical result:** Casts multi-parameter/non-monotone risk control as FWER multiple hypothesis testing (Bonferroni/Holm) over candidate grid $\Lambda$.
- **Assumptions & participant hierarchy:** Independent `CAL` units and FWER multiplicity penalty $\delta / M$; power-starved inside `CAL` at $m_{\text{eff}} = 15$–$23$, yet essential on `HELD` endpoint families.
- **Strongest comparator & overlap:** `CAL`-level LTT selection vs `FIT`-isolated selection + locked **`M = 2` Holm-Bonferroni family** on `HELD` `width_ratio` (`P0 6.7`).
- **Original contribution, improvement & falsification:** Eliminates LTT's $1/M$ `CAL` tax while strictly enforcing `width_p_holm < 0.05` (`0.001998`) via fail-closed raw recomputation in `score_e24b.py` (`P0 6.3`).

### 19.11 Janisch, Pevný & Lisý (Machine Learning 2024, 113(7):4487–4522) — `doi:10.1007/s10994-024-06565-4` / [`arXiv:1911.08756`](https://arxiv.org/abs/1911.08756)
- **Verified status & mathematical result:** Formulates Classification with Costly Features (CwCF) on nested hierarchical sets as an RL MDP trading point accuracy for sequential feature acquisition cost.
- **Assumptions & participant hierarchy:** Stationary MDP and known feature costs; provides **no** finite-sample distribution-free uncertainty guarantees or causal invariance tests.
- **Strongest comparator & overlap:** RL Deep Sets costly-feature stopping vs `E24-B` causal prefix stopping + conformal bag assurance.
- **Original contribution, improvement & falsification:** Replaces uncalibrated RL heuristics with finite-sample bag assurance verified by dual deterministic causal invariances: `NC_CAUSAL_PERTURBATION` (`0.0` future-data diff) and **`NC_FUTURE_MASK_INVARIANCE`** (`hw_max_abs_diff = 0.0`, `cert_state_diff_count = 0`, P0 `6.4`).

---

## Section 20 — Targeted Competitor Delta & Transfer Ledger (`2026-12-06`)

All public GitHub URLs were checked live via `git ls-remote` on `2026-12-06`; priority repositories (`T19`, `T36`, `T24` `claragarciaperez9` + `issagith` `6bcfe884`, `T11`, `T13`, `T04` `firdaouseloua/neurohackathon-2026`, `T06`, `T07`) are audited below and in Section 23.

| Competitor / Source | Verified Source & Commit | Exact Observed Result | Methodological / Artifact Limitation | Transferable Principle | Neon Independent Implementation | Measured Consequence (`E23-B` & Verified `E24-B` `53737fca`) |
|---|---|---|---|---|---|---|
| **Team 19 (Yeh & Oulfi)** | `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` @ `09fc4dd59a3e7377f3d6351aa5e749733922f762` | **222 HABS CURATED IDs**, 62ch EEG (0.5–48 Hz, 2s/0.5s, 90th-pct PTP). Pre-specified **30s raw-rest calibration** drops sensitivity **`-5.8 pp`** (`[-10.4, -1.3]`), **`-18.3 pp`** in frequent blinkers; post-hoc **blink-free 60s rest** **`+13.1 pp`**; **cross-day** drops **`-16 to -18 pp`**. | Output CSVs gitignored; single-threshold rejection with zero UQ; blink-clean gain post-hoc (not frozen). | Contaminated rest baselines degrade predictions and cross-day drift breaks unrobustified normalization. | Freeze `FIT` robust scales `(w_j^*, b_j)` and `wmax`-aware capped nested bag quantiles without uncalibrated Day-1 leakage. | **`E24-B` (`53737fca`):** `9/9` tests OK; 60 Day-2 + 6 Day-1 BDF E2E **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (`E24B_CAPPED_NESTED` `useful_ge80 = 0.9167` `[0.8500, 0.9833]`, `width_ratio = 0.02344`, `finite_avail = 1.0000`). |
| **Team 36 (Sutton et al.)** | `sashsutton/hack-paper-2026` @ `0e32dcd4f9ca470cb6c31da933145496ef3d14b3` (`d2b7137`) | **50 participants**, 38 test IDs (`1,806` LOPO-full; `364` LOPO/LOPO-LOTO). Video prior BA = `0.71`/`0.86`; `SSL-intra` BA = **`0.54 [0.51, 0.57]`** (`0.50` LOPO-LOTO — permutation null); `SSL-inter` identity retrieval **`59%`** vs `3%` chance (`27%` `SSL-intra`). | Collapses to chance (`0.50`) once stimulus confound broken; encoders memorize identity biometrics (`59%`); no UQ or causal checks. | Naive multimodal encoders memorize stimulus and identity; rigorous audits require participant disjointness and neutral controls. | Strictly participant-disjoint `FIT`/`CAL`/`HELD`, 5 neutral NCs, and direct reference comparators outside Holm family. | **`E24-B`:** All **5/5 NCs** passed (`NC_INVERTED` `3.5764x` rejected); `E24B_CAPPED_NESTED` cuts width `64.11%` vs `B_SIMPLE` (`0.3589x`) and `97.66%` vs `E19` (`0.02344x`). |
| **Team 24 (Clara García Pérez & Issa)** | `claragarciaperez9/24-team-neuroai-habs` @ `4f0f7602d82ae5e000e6f232d320adf2439ecc60` & `issagith/24-team-neuroai-habs` (`codex/causal-arousal-pipeline`) @ `6bcfe884` | `4f0f7602` switched to **causal IIR `sosfilt`**, `10s`/`2s` stride, exact video bounds, downweighted first `4s`, incremental `GRU`, and chronological 70/30; `issagith` `6bcfe884` implements stateful `sosfilt`, rest-only `RestState.fit`, HR/RMSSD availability bits (preventing `0.0` missingness), pre-filter artifact gating, crossed `GroupKFold`, and bit-exact streaming parity. | `4f0f7602` removed `GroupShuffleSplit` for within-participant 70/30 (same-subject leakage); no conformal UQ in either track. | Strictly causal filtering, HR availability bits (`never 0.0`), and prefix clipping must be paired with cross-participant disjointness and mask isolation. | Prefix causality (`NC_CAUSAL_PERTURBATION`), `P0-D` missingness isolation (`never 0.0`), cross-participant `FIT`/`CAL`/`HELD`, and `NC_FUTURE_MASK_INVARIANCE` (P0 `6.4`). | **`E24-B` / `E25-B`:** `NC_CAUSAL_PERTURBATION` (`0.0` pred/hw diff, `k_stop=3`) and `NC_FUTURE_MASK_INVARIANCE` (`hw_max_abs_diff = 0.0`, `cert_state_diff_count = 0`) passed; `P0-D` rejects `<=0`/NaN scales & missingness `0.0`. |
| **Team 11 (Agazzi et al.)** | `Louisagzz/hackaton-habs` `integration/team11-final` @ `9a6cd68b10a65aa074cb9d9094916b37712f84f1` | **Level 1 (`244` videos):** EEG+Resp arousal MAE `0.936 -> 0.885` (`-0.051 [-0.123, +0.022]`). **Level 2 (`19` reserved):** neural CDRA `1.6510` (`-0.0094`). **Phase 6 (`61` IDs):** ratings `1.572667` vs rest EEG `1.571220` (`-0.001448`), all 5 stopped cleanly. Past-session retrieval `47.73% -> 3.93%`; target-tuned `C` inflates `+13.14 pp`. | Point MAE only (no UQ); Level 1 shares viewers across themes; ECG/gaze excluded; rest diagnostic tied to first task window. | Frozen-reserve discipline, simultaneous FWER gates, honest negative reporting, and selection-bias diagnostics. | Simultaneous `M=2` Holm on `width_ratio` (P0 `6.7`), `100%` fail-closed `score_e24b` (P0 `6.3`), honest `E23-B` negative retention + `E24-B` constructive fix (`P0 6.6`). | **`E24-B`:** Eliminated `E23-B` `75%` `w_max` infeasibility (`useful_ge80: 0.1667 -> 0.9167`, `finite_avail = 1.0000`); exposed `E24B_DISCARD_CAP` `selective_refusal_flag = True`; both primary arms `width_p_holm = 0.001998 < 0.05`. |
| **Team 13 (Imran El Azri Ennassiri)** | `164Imran/164Imran.github.io` @ `5f62f7b0e9a20337368f19cf58b876be00625602` | Portfolio page referencing HABS Paris-Saclay Multimodal AI track alongside Hodgkin–Huxley demos. | Zero HABS code, data, or metrics. | Excluded from empirical baselines (verified public trace only). | Verified and kept outside comparator set. | `0` empirical weight. |
| **Team 04** | `firdaouseloua/neurohackathon-2026` @ `a57e6b57` / `0826f80e` (see Section 23.1) | Modular bad-channel, window-quality, and baseline-drift EEG preprocessing tests (`feature/eeg-preprocessing`); template README. | Preprocessing QC pipeline only; no full-cohort prediction benchmark or distribution-free UQ. | Structured signal QC gating must feed explicit availability masks rather than silent imputation. | Cross-checked in Section 23.1 (`Team 06` confirmed separately as `miakovlevv/habs-team06` @ `1c6a3312`). | `0` conformal UQ baseline overlap. |

---

## Section 21 — HABS Ecosystem & Organizer Verification (`2026-12-06`)

> **Direct Network / TLS Constraint Disclosure:** Direct local HTTPS requests to `https://habs.ai/`, `https://insights.habs.ai/`, and `https://hackathon.habs.ai/` failed local TLS verification (`x509` unknown authority). All facts below are verified via indexed web sources, live `git ls-remote`/`git clone`, and official local PDFs (`Hackathon_Guidelines.pdf` and `kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf`).

1. **Dataset (`HABSteam/multimodal-eeg-emotion` on Hugging Face):** **355 participants**, synchronized EEG, ECG, EDA, Respiration, Gaze/Pupil, and Video stimuli (`CURATED` + `PREPROCESSED` BDF + `.record_map`, `351 GB`). Eye tracking remains strictly blocked in Neon (`eye_access_violations == 0`).
2. **Hackathon Timeline (`hackathon.habs.ai`):** Paris-Saclay competition (`2–30 Nov 2026`, final wrap through Dec 2026) culminating in the **14 December 2026 Orsay finale (`16:30–20:30`)** for 10 finalist teams.
3. **Organizer / Scientific Leadership (`Domenico Guarino`):** Delivered KTH Digital Futures seminar (`Nov 5, 2026`): *"The organisation of experience: Neural persistence from neuronal ensembles to EEG microstates"* (`HABSlib` / `CognitiveOS`).
4. **Stimulus-Confound Benchmark (`Gerster et al.`):** `doi:10.64898/2026.06.12.731889` (`moritz-gerster/faced-stimulus-confound`) proves EEG emotion decoding collapses when stimulus identity is held out — corroborated by Team 36 (`LOPO-LOTO = 0.50`) and Team 11 (`Level 1`).
5. **Commercial Ecosystem (`HABS` / `insights.habs.ai`):** Microsoft × HABS ("Human-Aware AI", March 10, 2026), Publicis / Razorfish × HABS (`HABS Insights`, VivaTech June 2026), and NRJ Global × HABS (*"Audio Brain Impact"*, 33 participants: `+30%` attention, `+20%` memorization, `+40%` ad impact).

---

## Section 24 — Official Hackathon Deliverables & Jury Rubric Compliance

Directly extracted from `Hackathon_Guidelines.pdf` (Pages 4–5) and `kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf` (Page 26):

| Requirement / Dimension | Verified Official Specification | Neon Release Compliance (`E24-B`) |
|---|---|---|
| **1. GitHub Repository** | Minimal, clean, reproducible code (`1–2` clear READMEs/notebooks covering assumptions, splits, baselines, metrics). | Enforced cleanly (`FREEZE_E24B.md`, `score_e24b.py`, `SHA256SUMS.txt`, strict separation of local synthetic vs mounted evidence). |
| **2. Short Technical Paper (PDF)** | **`2 to 5 pages`** PDF with **`>= 2` clear figures**. | Release paper must follow `2–5` page budget and include `>= 2` figures (`FIT`/`CAL`/`HELD` capped assurance + `w_max` sweep / P0 witness plots). |
| **3. Presentation + Live Pitch** | Recorded PowerPoint (**journey, confusions, where AI failed/disagreed, next 4 weeks**); finalist pitch **`10 min + 5 min Q&A`**. | Highlights `E19` -> `E22-B` -> `E23-B` honest negative (`75%` `w_max` trap + P0 `6.1`–`6.7`) -> `E24-B` constructive solution. |
| **Jury Evaluation Weights** | **`15%`** Research question & scope · **`35%`** Method & evidence · **`25%`** Insight & learning · **`25%`** Reproducibility & communication | Highest weight (`35%`) matched by P0 witnesses, 5 NCs, `M=2` Holm gating, and `100%` fail-closed scorer. |
| **Negative Result Policy** | *"A well-supported negative result or a careful account of a limitation can be as strong as a successful model."* | Directly satisfied by retaining `E23-B` honestly alongside constructive `E24-B`. |

---

## Section 22 — Primary Literature Verification (`E25-B` SINGULARITY 7-Field Audit)

Every paper below was verified via `search_web` against PMLR, arXiv, JASA, JRSS-B, Annals of Applied Statistics, and Springer *Machine Learning* and grounded against executed **`E25-B` (`CODE_E25B_SHA = e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6`)** measurements. Note carefully that `E.TARGETS` in PhysioTrust has `J = 10` physiological targets (`4` EEG + `2` ECG + `2` EDA + `2` Resp).

### 22.1 Gao, Shan, Srinivas & Vijayaraghavan (ICML 2025, PMLR 267:18495–18527, `arXiv:2502.16658`)
- **(a) Verified result:** Proves distribution-free unrestricted volume optimality is impossible; proves restricted volume optimality over VC-bounded families (e.g., unions of $k$ intervals via Conformalized Dynamic Programming).
- **(b) Exact assumptions:** Exchangeable `(X_i, Y_i)` samples and finite VC dimension $d_{\text{VC}}(\mathcal{C}) < \infty$.
- **(c) Novelty overlap:** Restricted low-VC geometry before calibration aligns directly with `E25-B`'s 1-parameter capped nested family over `FIT`-frozen caps `b_j`.
- **(d) Transferable methodological principle:** Optimize multi-coordinate caps (`milp_frontier_e25b.py`) strictly in `FIT` under explicit budget $W_{\text{fit}}$, keeping `CAL` a 1-parameter rank calibration.
- **(e) Implemented consequence in E25-B:** HiGHS `solve_forward_milp_caps` / `solve_inverse_min_budget_milp` (`FIT` only) + 1D `calibrate_capped_nested_bags_e25b` on `CAL` (`op_units = ones(10)`, zero `CAL` overfitting).
- **(f) Falsification test:** `NC_CAL_SELECTION_LEAKAGE` (`m_eff = 17`) + `NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE` (`0.0` drift).
- **(g) Actual measured / cited result:** **Measured `E25-B` (`e5906768`, 60-BDF):** HiGHS `MILP_OPT` dominated `FIT` (`18/18` bags at `W*=5.390` vs `14/18` `SIMPLE_QUANTILE`), yet overfit `FIT`'s `EEG` tail (`99.90%` share), dropping held `useful_ge80` to `0.8667 [0.7667, 0.9333]` (`< 0.85` CI LB); **`E25B_SIMPLE_QUANTILE_CAPPED`** held **`0.9167 [0.8500, 0.9833]`**, **`width_ratio = 0.02411`** (`width_p_holm = 0.001998`).

### 22.2 Gazin, Heller, Marandon & Roquain (`InfoSP`/`InfoSCOP`, JRSS-B 2025, `arXiv:2403.12295`)
- **(a) Verified result:** Controls conditional False Coverage Rate (FCR $\le \alpha$) over a selected informative subset $\mathcal{S}$ of prediction sets.
- **(b) Exact assumptions:** Joint exchangeability and monotone selection rule $\mathcal{S}$.
- **(c) Novelty overlap:** Selective width thresholding vs unconditional operational useful coverage.
- **(d) Transferable methodological principle:** FCR $\le \alpha$ does not prevent `75%` refusal collapse (`E23-B`); operational gating must penalize refusals unconditionally.
- **(e) Implemented consequence in E25-B (`P0-E`):** Primary gate is **`session_fraction_useful_ge80_ci95[0] >= 0.85`** enforced fail-closed by `score_e25b/1` (refusing `formal`-only advancement).
- **(f) Falsification test:** Adversarial `bad_useful` test (`formal = [0.95, 1.0]`, `useful = [0.40, 0.70]`) in `test_campaign_e25b.py` + `p0_e` witness.
- **(g) Actual measured / cited result:** **Measured `E25-B`:** `score_e25b` cleanly refused forged `formal`-pass/`useful`-fail receipt (`stored_advancement_checks_contradiction:E25B_MILP_CAPPED_NESTED`); winner **`E25B_SIMPLE_QUANTILE_CAPPED`** achieved `finite_availability = 1.0000`, `useful_ge80 = 0.9167`.

### 22.3 Lee, Barber & Willett (ACM/IMS J. Data Sci., `arXiv:2306.06342`)
- **(a) Verified result:** Hierarchical exchangeability across clusters (`participants`) restores finite-sample marginal validity via cluster subsampling/reweighting.
- **(b) Exact assumptions:** Outer cluster exchangeability; arbitrary within-cluster correlation across repeated observations.
- **(c) Novelty overlap:** Matches HABS participant $\to$ session $\to$ window hierarchy and dual participant- vs query-balanced reporting (`P0-H` / `P0-G`).
- **(d) Transferable methodological principle:** Compress intra-session correlated queries into one participant bag score $T_i$ and prohibit claiming independent PAC zero-failure guarantees on cross-fitted folds (`[29, 27, 30, 26]`).
- **(e) Implemented consequence in E25-B:** Bag quantile $T_i$, `wid_participant_balanced` + `wid_query_pooled`, and `evidence_engine_e25b.py` refusing `PAC_RISK_CERTIFIED` on cross-fitted E19 folds.
- **(f) Falsification test:** `evidence_engine_e25b --scenario all` + `test_p0_h_evidence_engine_e25b_10_states`.
- **(g) Actual measured / cited result:** **Measured `E19` (`47458157945`):** `109` sessions (`4,195` queries), `ge80 = 0.90825688`, `pac_certified = False`; **Measured `E25-B`:** `10/10` states verified (`pac_eligible = False` on `mounted_e19_47458157945_aggregate_only`).

### 22.4 Angelopoulos, Bates, Candès, Jordan & Lei (`LTT`, Ann. Appl. Stat. 2025, `doi:10.1214/24-aoas1998`)
- **(a) Verified result:** Multi-parameter risk control via finite-sample p-values and FWER multiple testing (Bonferroni/Holm).
- **(b) Exact assumptions:** Independent `CAL` units; fixed candidate grid $\Lambda$; $1/|\Lambda|$ multiple-testing power cost.
- **(c) Novelty overlap:** Contrasts multi-arm FWER on `HELD` (`M=2` Holm) against single-parameter conformal calibration on `CAL`.
- **(d) Transferable methodological principle:** Keep optimization in `FIT` (`0` LTT penalty on `CAL`), and lock `M=2` Holm strictly on `HELD` `width_ratio`.
- **(e) Implemented consequence in E25-B (`P0-E`):** `PRIMARY_HOLM_ARMS = ("E25B_MILP_CAPPED_NESTED", "E25B_SIMPLE_QUANTILE_CAPPED")`, Holm arithmetic recomputed fail-closed from raw bootstrap draws in `score_e25b.py`.
- **(f) Falsification test:** `bad_holm` tamper check (`width_p_holm = 0.000123`) in `test_campaign_e25b.py`.
- **(g) Actual measured / cited result:** **Measured `E25-B` (`60-BDF`):** Both primary arms `width_p_raw = 0.000999`, `width_p_holm = 0.001998 < 0.05`; `bad_holm` refused cleanly.

### 22.5 Sampson & Chan (`arXiv:2406.04498`)
- **(a) Verified result:** Axis-aligned multivariate conformal hyperrectangles yielding asymptotic marginal balance across targets.
- **(b) Exact assumptions:** Exchangeable complete vectors; scale fit on `FIT`, scalar calibration on `CAL`.
- **(c) Novelty overlap:** **`E25B_SIMPLE_QUANTILE_CAPPED`** is the direct capped descendant of Sampson & Chan's balanced hyperrectangle comparator.
- **(d) Transferable methodological principle:** Test strong simple baselines head-to-head inside the same primary Holm family and matched declared budget $W_{\text{fit}}$.
- **(e) Implemented consequence in E25-B:** Compares `E19`, `B_SIMPLE_UNCAPPED`, `EQUAL_COORD_CAPPED`, `EQUAL_MOD_CAPPED`, `E25B_SIMPLE_QUANTILE_CAPPED`, `LAGRANGIAN_CAPPED`, `E25B_MILP_CAPPED_NESTED`, and `NC_INVERTED_CAPPED` at identical `W_fit`.
- **(f) Falsification test:** Direct `MILP_vs_SIMPLE_QUANTILE_CAPPED` and `60-BDF` matched-budget table.
- **(g) Actual measured / cited result:** **Measured `E25-B` (`60-BDF`):** **`E25B_SIMPLE_QUANTILE_CAPPED` WON (`selected_arm`)** over `MILP` (`useful_ge80 = 0.9167 [0.8500, 0.9833]` vs `0.8667 [0.7667, 0.9333]`, `wid = 3,621.73` `-97.59%` vs `E19`); `EQUAL_COORD_CAPPED` & `EQUAL_MOD_CAPPED` achieved `wid = 9.03` & `10.65` under generous `W_fit = 3,226.57` headroom.

### 22.6 Schlembach, Smirnov & Winands (`DCP-MT`, COPA 2025, PMLR 266:193–213)
- **(a) Verified result:** Multi-target dynamic conformal regions optimizing efficiency under joint validity on complete targets.
- **(b) Exact assumptions:** Complete observability across all $d$ targets; no hard per-coordinate budget cap.
- **(c) Novelty overlap:** Multi-coordinate efficiency under joint validity (`J = 10`).
- **(d) Transferable methodological principle:** Separate missingness masks (`req_mask`, `meas_mask`, `obs_mask`) and preserve fixed declared denominator $\omega_j = 1/J$ so subset requests never inflate width budgets.
- **(e) Implemented consequence in E25-B (`P0-D` & `P0-G`):** Dual `observed_subset_explicit` + `strict_complete_required` evaluation and invariant budget `sum_{j in active} 2 * omega_j * h_j <= W_fit`.
- **(f) Falsification test:** 4-query `P0-D` witness + `[1, 9]` coordinate subset witness (`P0-G`).
- **(g) Actual measured / cited result:** **Measured `E25-B`:** `P0-D` rejected empty/all-missing `0.0` shortcuts (`EXCLUDED_EMPTY_REQ`, `EXCLUDED_ALL_MISSING`, `MEASUREMENT_INVALID_INF`, strict `all_inf=True`); `P0-G` `[1, 9]` emitted **`declared_wid = 0.8000 <= W_fit = 4.0`** (`missing_coord_weight_share = 0.8000`, vs `E24-B` `subset_wid = 4.0`).

### 22.7 Liang, Zhu & Barber (JASA 2026, `doi:10.1080/01621459.2026.2663588` / `arXiv:2408.07066`)
- **(a) Verified result:** Minimum-width selection on `CAL` breaks exchangeability ($\mathcal{O}(\sqrt{(\log M)/n})$ loss); `FIT`-isolated selection preserves exact validity.
- **(b) Exact assumptions:** Exchangeable `(X_i, Y_i)`; finite $M$.
- **(c) Novelty overlap:** Prevents both `CAL` selection leakage and subtle `FIT`/`CAL` scale leakage (`pop.scale` vs `pop_s.scale`, `P0-F`).
- **(d) Transferable methodological principle:** Eliminate ALL dependence on `train = fit + cal_` (`pop.scale`) inside `FIT`; use `op_units = ones(J)` everywhere before `HELD`.
- **(e) Implemented consequence in E25-B (`P0-F`):** `fit_tail_caps_and_milp_params` runs strictly on `fit` (`pop_s.scale`); `NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE` verifies invariance live.
- **(f) Falsification test:** Perturbing outer `CAL` (`*50 + 100`) on `24`-person cohort (`run_part_b.py` + `test_p0_f`).
- **(g) Actual measured / cited result:** **Measured `P0-F` Witness:** `E24-B` caps drifted by **`6.0799`**; **`E25-B`** achieved exact **`max_abs_diff = 0.0`** across `c`, `w_star`, `w_simple`, `milp_caps`, `W_fit`, and `tau_stop`.

### 22.8 Bates et al. (`RCPS`, `arXiv:2101.02703`) & Angelopoulos et al. (`CRC`, ICLR 2024, `arXiv:2208.02814`)
- **(a) Verified result:** RCPS PAC calibration-conditional UCBs and CRC monotone expected risk control ($L_i(\lambda_{\max}) \le \alpha$).
- **(b) Exact assumptions:** Bounded caps $b_j$ break CRC's $L_i(C_{\max}) \le \alpha$ condition ($T_i = +\infty$ gives loss `1`), while small $m_{\text{eff}} < 22$ invalidates PAC RCPS claims.
- **(c) Novelty overlap:** Exact marginal vs PAC separation (`22 / 29 / 36` zero-failure table) + `SATURATED_AT_CMAX` bound.
- **(d) Transferable methodological principle:** Never conflate `SATURATED_AT_CMAX` with `max finite cal score` (`P0-A/B`), and enforce exact `[min(k, F_all) - 1{F_all == 1}]/(m+1)` combinatorics (`P0-C`).
- **(e) Implemented consequence in E25-B:** Typed `cal_state` + `effective_threshold_tagged` (`{"__physiotrust_cmax__": 1.0}`) + `exhaustive_loo_theorem_check()` + `min_indep_zero_failure_groups(0.90)` in `evidence_engine_e25b.py`.
- **(f) Falsification test:** `exhaustive_loo_theorem_check(m=11, delta=0.10)` across all `4,096` LOO configurations (`p0_abc`).
- **(g) Actual measured / cited result:** **Measured `E25-B`:** `E24-B` emitted `q = 0.50` while `saturated=True`; `E25-B` emitted `SATURATED_AT_CMAX` + `{"__physiotrust_cmax__": 1.0}`, passed **`12/12`** `F_all` regimes (`F_all=1 -> 0.0 == 0.0` across `144` splits), and verified `min_indep_zero_failure_groups = 22 / 29 / 36`.

### 22.9 Janisch, Pevný & Lisý (Machine Learning 2024, 113(7):4487–4522, `doi:10.1007/s10994-024-06565-4`)
- **(a) Verified result:** Sequential costly-feature classification (CwCF) over hierarchical inputs via RL MDP.
- **(b) Exact assumptions:** Known additive feature costs; no finite-sample distribution-free error bounds or future-mask invariance checks.
- **(c) Novelty overlap:** Prefix acquisition `k = 1..10` (`C2` replay) under latency/budget constraints.
- **(d) Transferable methodological principle:** Separate heuristic acquisition (`ACQUISITION_HEURISTIC_RECOMMENDATION`) from conformal certification, enforce `0.0` future invariance (`NC_CAUSAL_PERTURBATION` + `NC_FUTURE_MASK_INVARIANCE`), and separate window duration from sub-ms compute latency.
- **(e) Implemented consequence in E25-B:** `benchmark_latency_e25b.py` + `evidence_engine_e25b.py` state #6 + both causal NCs.
- **(f) Falsification test:** `benchmark_latency_e25b.run_benchmark(n_iters=150)` + `NC_CAUSAL_PERTURBATION` + `NC_FUTURE_MASK_INVARIANCE`.
- **(g) Actual measured / cited result:** **Measured `E25-B` (`LATENCY_BENCHMARK.json`):** `0.0` diff on both causal NCs; conformal/gating stack `3..8` runs in **`0.447 ms` median** (`0.533 ms` p95), full 8-component sum **`343.287 ms` median** (`529.782 ms` p95), `C2` replay `k=1..10` runs **`4.99 ms -> 84.87 ms`** median, offline FIT MILP `167.93 ms`.

---

## Section 23 — Public Competitor Refresh & Retraction (`2026-12-06`)

### 23.1 Explicit Retraction & Correction of Earlier `seq #98` Team 04 Attribution Error
- **Correction:** Earlier draft `seq #98` erroneously marked **Team 04** as `NOT_LOCATED` and confused `firdaouseloua/neurohackathon-2026` under Team 06. Live `2026-12-06` verification confirms:
  - **`firdaouseloua/neurohackathon-2026` IS Team 04** (`main` = `a57e6b571e01d5815dc609f66a46019b6825b081`, `feature/eeg-preprocessing` = `0826f80e53bbe0b00ca8ef059cc183020619a2bc` — modular bad-channel / window-quality / baseline-drift preprocessing tests, template README).
  - **`miakovlevv/habs-team06` IS Team 06** (`main` = `1c6a3312cb28fd38d6108df5accf7d6af4abfb7f`, `37` explore / `219` untouched IDs, GSR `2–12s` `+0.007` AUC $p=0.020$).

### 23.2 Deep Audits of Newly Verified Priority Repos (`2026-12-06`)
1. **Team 07 (`alexandre-martel/habs-EEG` @ `f047cdfd28869b643c16a6c2b2b2aab818d380e6`, Dec 6 02:20):** 4-page `paper.pdf`, 3 figs, source-bound `numbers.json`, `208` two-day participants. Single-session fingerprints (`91–99.5%`) collapse cross-day (`6.9–38.4%`); 11-judge Day-1$\to$2 ensemble hits **`97.12%` rank-1** (`open-set AUC = 0.97`), while 140h EEG SSL gives zero gain. **Neon strictly rejects biometric re-ID** (complying with HABS non-re-ID goal), transferring ONLY cross-day artifact drift separation and strict `RESULTS.json -> figures -> paper` source-binding.
2. **Team 24 Dual Track (`claragarciaperez9/24-team-neuroai-habs` `4f0f7602` + `issagith/24-team-neuroai-habs` `codex/causal-arousal-pipeline` `6bcfe884`):** `6bcfe884` implements stateful `sosfilt`, rest-only `RestState.fit`, HR/RMSSD availability bits (preventing `0.0` missingness), pre-filter artifact gating, crossed participant $\times$ video `GroupKFold`, and bit-exact streaming parity tests. Transfers directly into `E25-B` `P0-D` missingness isolation (`never 0.0`) and `NC_CAUSAL_PERTURBATION`.

### 23.3 Live `2026-12-06` Complete Public Field Summary (`18` Repos Verified via `git ls-remote`)

| Team | Public Repository | Verified `2026-12-06` SHA | Verified Public Evidence & Scope Contrast vs Neon `E25-B` |
|---|---|---|---|
| **T01** | `vivientraining-art/neuro-ai-team01` | `6745c7a48c96f6af8df7ee65aac2fc5fc3c0c6f0` | `337` IDs: between-video HR deceleration `+1.08 bpm`, within-video $p=0.36$; descriptive only, no UQ |
| **T03** | `mohamedsadokaissaoui/Habs-Neuro-AI` / `MohamedKlila25` | `138ff389...` / `095b2b07...` | Early template / `feature/multimodal-analysis` (`d6436ad7`) |
| **T04** | `firdaouseloua/neurohackathon-2026` | **`a57e6b57` / `0826f80e`** | Corrected attribution (`#109`): modular EEG preprocessing + QC tests; no full-cohort UQ |
| **T05** | `ShuaiLUO2024/habs-team05-physio-sync` | `161ac0de78c9dd351d95f4189ed6ef9264a397ce` | `192` IDs preregistered: 18 tests equivalent to 0 ($\pm 0.05$), CLIP $\rho=0.80/0.88$, eye excluded |
| **T06** | `miakovlevv/habs-team06` | **`1c6a3312cb28fd38d6108df5accf7d6af4abfb7f`** | `37` dev / `219` untouched IDs: GSR `2–12s` `+0.007` AUC ($p=0.020$, $N=98$); no UQ |
| **T07** | `alexandre-martel/habs-EEG` | **`f047cdfd28869b643c16a6c2b2b2aab818d380e6`** | `208` IDs 4-page re-ID paper (`97.12%` cross-day rank-1); Neon rejects re-ID, adopts source-binding |
| **T09** | `HibvKh/habs-team09` | `38a52ee8f0cfd49e9d180c05b3accab4c56655f1` | Rest-subtraction AUC `0.536` vs `0.508` chance |
| **T11** | `Louisagzz/hackaton-habs` (`integration/team11-final`) | **`9a6cd68b10a65aa074cb9d9094916b37712f84f1`** | `244` videos / `61` IDs Phase 6: ratings `1.5727` vs rest `1.5712` (honest negative stop); point MAE only |
| **T12** | `mathiaschebbah/habs` | `1d7837b06b844d00df37d82d9366e3f50e0f9d18` | `228` IDs nested theme $\times$ ID (`AUC 0.5673`), causal/SHA provenance; no conformal sets |
| **T13** | `164Imran/164Imran.github.io` | `5f62f7b0e9a20337368f19cf58b876be00625602` | Personal portfolio mention only |
| **T14** | `Nimbleredsquirrel/habs_hack_team14` | `f543b4584fca4d19027895351c9a71405713fc72` | Unmodified starter template |
| **T18** | `erwan-achat/habs-multimodal-ai` | `5962d62925767b66c05a0e30026dd23bf4161d11` | CUDA disentanglement runs; no committed result tables |
| **T19** | `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` | **`09fc4dd59a3e7377f3d6351aa5e749733922f762`** | `222` IDs: 30s raw rest drops `-5.8 pp` (`-18.3 pp` blinkers), cross-day `-16..-18 pp` |
| **T23** | `Rayan-Alshamaly/hackathon-habs` | `ab5d0bd2f3edc45fb2e98717697260026a372024` | `15`-ID profiling, inactive since Nov 22 |
| **T24** | `claragarciaperez9` / `issagith/24-team-neuroai-habs` | **`4f0f7602`** / **`6bcfe884`** | Causal `sosfilt`, `RestState`, HR availability bits, bit-exact streaming tests |
| **T32** | `HazourliTasnim/habs-totally-spies` | `71a489faef4cc6e2cc08240a93ffecfd2856811c` | `314` IDs: physiology $r=0.14/0.19$ vs video $0.63/0.89$; unseen-video EEG Holm $r=0.08$ |
| **T35** | `sofiazabour/neuroguard-ai` | `b238b908ef2b6f88920a070fb962b36b7d05b0c7` | Causal artifact flagger (`0.47 ms` median) on single recording |
| **T36** | `sashsutton/hack-paper-2026` | **`0e32dcd4f9ca470cb6c31da933145496ef3d14b3`** | `50` IDs CNN: `SSL-intra` LOPO-LOTO = `0.50` null; `SSL-inter` `59%` person re-ID shortcut |

---

## Section 27 — Official Criteria, Weights & Deadlines Cross-Check (All 3 Official Sources)

1. **Official Rules — Article 6 (*Classement*, `habs.ai`):** **5 cumulative criteria (NO numeric weights — never invent Article 6 weights):** Prediction Performance, Interpretability & Internal Validation, Clarity & Structure of Deliverables, Impact on HABS's Work (`HABS Insights`/`Sensora`/`Lab`), and Exceeding Starting Baselines.
2. **Technical Guide (`Hackathon_Guidelines.pdf`, Pages 4–5):** Exact published rubric weights **`35%` Method & evidence · `25%` Insight & learning · `25%` Reproducibility & communication · `15%` Research question & scope**; deliverables: minimal repo (`1–2` READMEs), recorded PPTX (*confusions, AI failures, learning, next 4 weeks*), **`2–5` page PDF** with **`>= 2` figures**; negative results explicitly valued equally when rigorous.
3. **Kickoff Deck (`kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf`, Pages 7, 12, 23–28):** `6` un-weighted pitch criteria (`Relevance, Innovation, Technical Quality, Feasibility, Presentation, Quality of answers`), Jury (O. Locufier, M. Galante, S. Jacquir Houssen, P. Ciuciu, E. Lopez [Microsoft], X. Apolinarski), timeline (**Nov 30** final submission, **Dec 10** 10 finalists announced, **Dec 14** Paris-Saclay Orsay Grand Final `10 min` pitch + `5 min` Q&A).


