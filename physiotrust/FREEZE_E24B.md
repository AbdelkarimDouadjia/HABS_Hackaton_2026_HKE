# Frozen Protocol — PhysioTrust Neon E24-B: Feasibility-Aware Capped Nested Hierarchical Assurance

**Status:** FROZEN PRE-OUTCOME SPECIFICATION (`E24-B`, collision-free constructive successor superseding `E23-B` for mounted queue while preserving `E22-B` & `E23-B` intact).
**Scope:** Pinned non-Cohort-1 organizer mount release (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded prior to outcome access; eye streams hard-blocked via `raw/guard.py` (`eye_access_violations == 0`).

---

## 1. Resolution of All P0 Referee Findings (6.1–6.7)

1. **6.1 Unit Consistency (`units`):** Both realized error $u_{e,j} = |y_j - \hat{y}_j| \cdot \text{units}_j$ and half-widths $h_j(q, x)$ are evaluated in identical `pop_s` units across `formal_cell`, `useful_cell`, `isc`, `mae`, and feasibility score $R(x, y)$.
2. **6.2 Aggregation Parity:** Every arm reports **participant/session-balanced** (primary matching E19), **query-pooled**, and **coordinate-balanced** means explicitly (`wid_participant_balanced`, `wid_query_pooled`, `wid_coordinate_balanced`, etc.).
3. **6.3 100% Fail-Closed `score_e24b.py`:** Never trusts stored `passed_all`, `decision`, `selected_arm`, `width_holm_rejected`, or refusal flags; recomputes every gate from validated numeric fields and refuses any contradiction.
4. **6.4 Prediction-Time Eligibility (`req_mask`):** Operational half-widths $h_j(q, x)$, cap checks, `useful_cert`, and issued widths depend **strictly** on prediction-time observable `req_mask` (finite positive $s_j(x)$), never inspecting future outcome missingness `np.isfinite(err)`.
5. **6.5 Honest Inner-Calibration `+inf` Handling:** Inner FIT selector never strips `+inf` to substitute an empirical quantile; explicitly distinguishes `insufficient_inner_cal` ($m_{\text{eff}} < 9$) from `genuinely_infinite_scores` ($m_{\text{eff}} \ge 9$, $q_{\text{inner}} = +\infty$) and disqualifies infeasible candidates.
6. **6.6 Selective Refusal Accounting:** Tracks full participant-level (`matched_population_audit`) and query-level (`query_level_matched_audit`) availability across all eligible queries, coordinate availability deltas, and participant-balanced useful coverage.
7. **6.7 Endpoint-Consistent Advancement:** Primary efficiency endpoint is `width_ratio` (`<= 0.85` AND recomputed Holm `width_p_holm < 0.05` on `width_ratio` itself; `isc_ratio` logged strictly as secondary exploratory).

---

## 2. Capped Nested Family & Feasibility Nonconformity Score

- **FIT-Frozen Coordinate Caps (`b_j`):** Fitted strictly on 2-fold OOF `FIT` residuals (`CAL`/`HELD` untouched) with geometric-mean-1 weights $w_j^*$ and `mean_j(2 * b_j) <= w_max_fit`.
- **Capped Half-Width:** $h_j(q, x) = \min\big(q \cdot s_j(x) \cdot \text{units}_j,\; b_j\big)$.
- **Feasibility Score $R(x, y)$:** For required coordinates $j \in \text{req}$ with $s_j > 0$ finite:
  $$R(x, y) = \begin{cases} +\infty & \text{if } \exists j \in \text{req} : u_{e,j} > b_j \text{ or } s_j \le 0 \text{ or } \neg\text{finite}(s_j), \\ \max_{j \in \text{req}} \dfrac{u_{e,j}}{s_j \cdot \text{units}_j} & \text{otherwise.} \end{cases}$$
- **Participant Bag Score $T_i$:** Ordered $\lceil 0.80 n_i \rceil$-th value of $R(x_q, y_q)$ across bag $i$'s originally eligible queries ($+\infty$ if unachievable even at ceiling $C_{\max}$).
- **Sharp Conditional & Infeasibility Bounds:** Let $k = \lceil (m+1)(1-\delta) \rceil$ and $F = \#\{i \le m : T_i < +\infty\}$. When $m < 9$ ($k > m$), abstain with $+\infty$. When $k \le m$: if $k \le F$, set $Q = T_{(k)}$; if $F < k$, saturate at $C_{\max}$ ($h_j = b_j$). Operational useful event is $T_{\text{new}} \le Q \wedge T_{\text{new}} < +\infty$ ($+\infty$ is always failure), satisfying $\mathbb{P}(T_{\text{new}} \le Q \wedge T_{\text{new}} < +\infty) \ge 1 - \delta - \mathbb{P}(T_{\text{new}} = +\infty)$ and conditional ceiling coverage $\min(k, F)/(m+1)$.

---

## 3. Evaluated Arms & Mandatory Negative Controls

- **Primary Holm Family (2 arms, `BOOT=1000`, `seed=20261205`):** `E24B_CAPPED_NESTED`, `E24B_FIT_SELECTOR_CAPPED`.
- **Reference & Ceiling Comparators (outside Holm):** `E19_INCUMBENT`, `B_SIMPLE_QUANTILE_BOX`, `E24B_DISCARD_CAP`, `E24B_SATURATION_CMAX`, `NC_INVERTED_TAIL_WEIGHTS`.
- **5 Negative Controls:**
  1. `NC_INVERTED_TAIL_WEIGHTS` (`1 / w_j^*` degrades width vs `C1` / `E24B_CAPPED_NESTED`).
  2. `NC_CAUSAL_PERTURBATION` (corrupting $k > k_{\text{stop}}$ gives `0.0` pred/width diff).
  3. `NC_SMALL_M8_ABSTENTION` ($m_{\text{eff}} = 8 \implies +\infty$).
  4. `NC_CAL_SELECTION_LEAKAGE` ($m_{\text{eff}} = 17$ FIT vs CAL selection MC + Section 10 math).
  5. `NC_FUTURE_MASK_INVARIANCE` (corrupting future `np.isfinite(err)` yields `0.0` change in prediction-time issued `h_j`, `useful_cert`, and operational width).
