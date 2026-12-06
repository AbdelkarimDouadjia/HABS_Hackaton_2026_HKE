# Theorem: Feasibility-Aware Capped Nested Hierarchical Assurance & Exact Conditional Guarantees (Campaign E24-B)

**Module:** [`physiotrust/campaign_e24b.py`](../../physiotrust/campaign_e24b.py) · **Frozen Spec:** [`physiotrust/FREEZE_E24B.md`](../../physiotrust/FREEZE_E24B.md) · **Evidence Engine:** [`physiotrust/evidence_engine_neon.py`](../../physiotrust/evidence_engine_neon.py)

---

## 1. The Capped Nested Interval Family & Feasibility Score $R(x, y)$

In E23-B (`E23B_USEFUL_CERT`), filtering queries post-hoc against a width budget $2 h_j \le w_{\max}$ broke Conformal Risk Control's boundary condition $L_i(\lambda_{\max}) \le \alpha$ whenever residual scale exceeded the budget ($75\%$ query refusal on 60 synthetic BDFs: `useful_coverage = 0.2000`).

In **E24-B (`E24B_CAPPED_NESTED`)**, every scaling direction `(w_j^*, b_j)` is frozen inside `FIT`, and intervals follow the 1-parameter **capped nested family** indexed by $q \in [0, C_{\max}]$:
$$h_j(q, x) = \min\!\big(q \cdot s_j(x) \cdot u_j,\; b_j\big), \qquad I_j(q, x) = \big[\hat{y}_j(x) - h_j(q, x),\; \hat{y}_j(x) + h_j(q, x)\big].$$
Define the **query-level feasibility nonconformity score** over `req_mask`-eligible coordinates $j \in \mathcal{J}(x)$ (strictly invariant to post-prediction outcome availability, P0 `6.4`):
$$r(x, y) = \max_{j \in \mathcal{J}(x)} \begin{cases} \dfrac{|y_j - \hat{y}_j(x)| \cdot u_j}{s_j(x) \cdot u_j}, & |y_j - \hat{y}_j(x)| \cdot u_j \le b_j, \\[8pt] +\infty, & |y_j - \hat{y}_j(x)| \cdot u_j > b_j. \end{cases}$$
For participant bag $i$ with $n_i$ eligible queries, the $\epsilon = 0.20$ session-fraction bag score is the exact order statistic:
$$T_i = \operatorname{sort}\big(\{r(x_{i,q}, y_{i,q})\}_{q=1}^{n_i}\big)_{\lceil (1 - \epsilon) n_i \rceil - 1} \in [0, C_{\max}] \cup \{+\infty\}.$$
Crucially, $T_i < +\infty \iff$ **at least $\lceil 0.80 \, n_i \rceil$ queries in bag $i$ are simultaneously coverable within coordinate caps $\{b_j\}$ at the saturation ceiling $q = C_{\max}$** (i.e., $h_j(C_{\max}, x) = b_j$).

---

## 2. Theorem (`calibrate_capped_nested_bags`)

Let $T_1, \dots, T_m, T_{\text{new}}$ be exchangeable bag scores in $[0, C_{\max}] \cup \{+\infty\}$, $\delta \in (0, 1)$ (`delta = 0.10`), rank $k = \lceil (m + 1)(1 - \delta) \rceil$, and let $F = \#\{i \in \{1,\dots,m\} : T_i < +\infty\}$ be the count of finite calibration bags.

Define the **Saturation-Aware Calibration Rule**:
1. If $m < 9$ ($k > m$): emit $Q = +\infty$ (`INSUFFICIENT_CAL_M_EFF` — mandatory abstention, `NC_SMALL_M8_ABSTENTION`).
2. If $m \ge 9$ and $F = 0$: emit $Q = +\infty$ (`FAMILY_CAP_INFEASIBLE`).
3. If $m \ge 9$ and $1 \le F < k$: **saturate at ceiling $C_{\max}$** (`SATURATED_AT_CMAX`, issuing $h_j = b_j$ on every coordinate) instead of discarding calibration or refusing all predictions.
4. If $m \ge 9$ and $F \ge k$: emit the $k$-th smallest bag score $Q = T_{(k)} \le C_{\max}$ (`FINITE_CERTIFIED`).

**Guarantees (exact finite-sample proofs):**
- **(A) Unconditional Useful Assurance:** Because $\mathbf{1}\{T_{\text{new}} \le Q\} \ge \mathbf{1}\{T_{\text{new}} \le Q_{\text{formal}}\} - \mathbf{1}\{T_{\text{new}} = +\infty\}$ where $Q_{\text{formal}} = T_{(k)} \in [0, +\infty]$ yields $\mathbb{P}(T_{\text{new}} \le Q_{\text{formal}}) \ge \frac{k}{m+1} \ge 1 - \delta$ by exchangeability, saturation at $C_{\max}$ whenever $F < k$ achieves:
  $$\mathbb{P}\!\big(T_{\text{new}} \le Q \;\wedge\; T_{\text{new}} < +\infty\big) \;\ge\; 1 - \delta - \mathbb{P}(T_{\text{new}} = +\infty).$$
- **(B) Conditional-on-Realized-$\min(k, F)$ Assurance:** For every non-empty realization of $(T_1,\dots,T_m)$ with $F$ finite scores (counting $+\infty$ as larger than every finite value), exchangeability over the sorted multiset of $(m+1)$ scores yields exact conditional coverage under saturation:
  $$\mathbb{P}\!\big(T_{\text{new}} \le Q \;\wedge\; T_{\text{new}} < +\infty \;\big|\; \min(k, F)\big) \;\ge\; \frac{\min(k, F)}{m + 1}.$$
  Unlike `E24B_DISCARD_CAP` (which drops to $0$ useful coverage whenever $F < k$), `E24B_CAPPED_NESTED` attains the sharp $\min(k, F)/(m+1)$ ceiling smoothly across every regime.

---

## 3. Executed 9 Edge-Case Table & `Uniform[0, L]` Witness (`RESULTS.json`)

Every discrete boundary case was executed verbatim via `C24B.calibrate_capped_nested_bags`:

| Case ID | $m_{\text{eff}}$ | $k_{\text{rank}}$ | $F$ | Status | Output $Q$ | `min(k, F)/(m+1)` | `1 - delta - pinf_est` |
|---|---|---|---|---|---|---|---|
| `m0_empty` | `0` | `1` | `0` | `INSUFFICIENT_CAL_M_EFF` | `+inf` | `0.0000` | `0.0000` |
| `m8_k9_lt_min` | `8` | `9` | `8` | `INSUFFICIENT_CAL_M_EFF` | `+inf` | `0.0000` | `0.9000` |
| `m9_k9_F9` | `9` | `9` | `9` | `FINITE_CERTIFIED` | `9.0` | `0.9000` | `0.9000` |
| `m9_k9_F0_infeasible` | `9` | `9` | `0` | `FAMILY_CAP_INFEASIBLE` | `+inf` | `0.0000` | `-0.1000` |
| `m19_k18_F10_saturated` | `19` | `18` | `10` | `SATURATED_AT_CMAX` | `C_max (1.0)` | `0.5000` | `0.4263` |
| `m19_k18_F18_boundary` | `19` | `18` | `18` | `FINITE_CERTIFIED` | `18.0` | `0.9000` | `0.8474` |
| `m19_k18_F19_all_fin` | `19` | `18` | `19` | `FINITE_CERTIFIED` | `18.0` | `0.9000` | `0.9000` |
| `m19_k18_ties` | `19` | `18` | `19` | `FINITE_CERTIFIED` | `2.5` | `0.9000` | `0.9000` |

**Monte Carlo `Uniform[0, L]` + `p_inf = 0.08` Witness (`m = 19, k = 18, delta = 0.10, n_mc = 1000, seed = 20261205`):**
- `E24B_DISCARD_CAP` useful probability: **`0.4360`** (collapses whenever random `F < 18`!)
- `E24B_CAPPED_NESTED` useful probability: **`0.8590`** (strictly above `1 - delta - p_inf = 0.8200` and tightly matching `E[min(k, F)/(m+1)] = 0.8619`, below ceiling `cmax_ceiling_prob = 0.8970`).

---

## 4. `w_max` Sweep Witness (`n_cal = 45, n_held = 120, q_uncapped = 3.5903`)

| `w_max` Cap | `cal_feasible_F` / `45` | `E24B_DISCARD_CAP` `useful_cov` (`finite_avail`) | `E24B_CAPPED_NESTED` `useful_cov` (`finite_avail`) | `E24B_CAPPED_NESTED` `wid` | `E24B_SATURATION_CMAX` `wid` |
|---|---|---|---|---|---|
| `2.5` | `0` | `0.0000` (`0.00`) | `0.0000` (`0.00` — `FAMILY_CAP_INFEASIBLE`) | `null` | `2.5000` (`useful_cov=0.1986`) |
| `4.8` | `3` (saturated) | **`0.0000`** (`0.00`) | **`0.7126`** (`1.00`) | `4.8000` | `4.8000` |
| `6.0` | `36` (saturated) | **`0.0000`** (`0.00`) | **`0.8329`** (`1.00`, `ge80=0.8083`) | `6.0000` | `6.0000` |
| `8.0` | `43` (interior `q=3.5903`) | `0.8971` (`1.00`) | **`0.8971`** (`1.00`, `ge80=0.9917`) | **`7.1807`** | `8.0000` |

---

## 5. 8-State Minimum Sufficient Evidence Engine (`evidence_engine_neon.py`)

`python -m physiotrust.evidence_engine_neon --scenario all` deterministically produces all **8 operational states** (`all_8_states_covered = True`), distinguishing `MEASUREMENT_VALID`, `MEASUREMENT_LIMITATION`, `FORMAL_ASSURANCE_AVAILABLE`, `USEFUL_FINITE_PREDICTION`, `INSUFFICIENT_CALIBRATION_EVIDENCE` (`m_eff < 9`), `FAMILY_CAP_INFEASIBLE` (`F = 0`), `ACQUISITION_RECOMMENDED` (gap to PAC RCPS `m >= 22`), and `CERTIFICATION_UNAVAILABLE`.
