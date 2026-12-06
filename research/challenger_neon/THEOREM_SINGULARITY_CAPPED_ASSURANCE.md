# Theorem: Singularity Feasibility-Aware Capped Nested Assurance & Exact Combinatorial Bounds (E25-B)

**Implementation:** [`physiotrust/campaign_e25b.py`](../../physiotrust/campaign_e25b.py) · **MILP Solver:** [`physiotrust/milp_frontier_e25b.py`](../../physiotrust/milp_frontier_e25b.py) · **Evidence Engine:** [`physiotrust/evidence_engine_e25b.py`](../../physiotrust/evidence_engine_e25b.py)

---

## 1. Exact Combinatorial Theorem (`calibrate_capped_nested_bags_e25b`, P0-A/B/C)

Let $T_1, \dots, T_m, T_{\text{new}} \in [0, C_{\max}] \cup \{+\infty\}$ be exchangeable participant-bag feasibility scores with rank $k = \lceil (m+1)(1-\delta) \rceil$ ($\delta = 0.10$), `CAL` finite count $F_{\text{cal}} = \#\{i \le m : T_i < +\infty\}$, and combined finite count $F_{\text{all}} = F_{\text{cal}} + \mathbf{1}\{T_{\text{new}} < +\infty\}$.

Under the typed rule:
- $k > m$ ($m < 9$): `cal_state = "REFUSED_INSUFFICIENT_M_EFF"`, $Q = +\infty$.
- $F_{\text{cal}} = 0$: `cal_state = "REFUSED_ALL_INFEASIBLE_CAL"`, $Q = +\infty$.
- $1 \le F_{\text{cal}} < k$: `cal_state = "SATURATED_AT_CMAX"`, **`effective_threshold_tagged = C_max`** (never conflated with `max_finite_cal_score_diagnostic`).
- $F_{\text{cal}} \ge k$: `cal_state = "FINITE_RANK_Q"`, $Q = T_{(k)}^{\text{cal}}$.

**Exact Theorem (`P0-C`):** For every $k \le m$ and every total finite count $F_{\text{all}} \in \{0, \dots, m+1\}$:
$$\mathbb{P}\!\big(T_{\text{new}} \le Q \;\wedge\; T_{\text{new}} < +\infty \;\big|\; F_{\text{all}}\big) \;\ge\; \frac{\min(k, F_{\text{all}}) - \mathbf{1}\{F_{\text{all}} = 1\}}{m + 1},$$
and $0$ when $k > m$.

**Proof of the $F_{\text{all}} = 1$ boundary correction:**
When $F_{\text{all}} = 1$, exactly one of the $m+1$ exchangeable bags is finite. With probability $1/(m+1)$, that sole finite bag is $T_{\text{new}}$, leaving $F_{\text{cal}} = 0$ so `CAL` emits `REFUSED_ALL_INFEASIBLE_CAL` ($Q = +\infty \implies 0$ useful hits); with probability $m/(m+1)$, $T_{\text{new}} = +\infty \implies 0$ useful hits. Hence exact conditional useful probability at $F_{\text{all}} = 1$ is **`0 = (min(k, 1) - 1)/(m + 1)`** (refining E24-B's `min(k, F)/(m+1)` formula). For every $F_{\text{all}} \ge 2$, whenever $T_{\text{new}} < +\infty$ we have $F_{\text{cal}} = F_{\text{all}} - 1 \ge 1$: if $F_{\text{all}} \le k$ saturation covers all $F_{\text{all}}/(m+1)$ finite placements, while if $F_{\text{all}} > k$ then $F_{\text{cal}} \ge k$ and exchangeability covers at least $k/(m+1)$ placements. Summing over $F_{\text{all}}$ yields the unconditional guarantee $\mathbb{P}(T_{\text{new}} \le Q \wedge T_{\text{new}} < +\infty) \ge 1 - \delta - \mathbb{P}(T_{\text{new}} = +\infty)$.

**Exhaustive LOO Combinatorial Verification (`m = 11, k = 11, delta = 0.10`, all `4,096` subsets):**

| $F_{\text{all}}$ | Total LOO Splits | Useful Hits | Exact Empirical Prob | Exact Theorem Bound | Status |
|---|---|---|---|---|---|
| `0` | `12` | `0` | `0.000000` | `0.000000` | `PASS` |
| `1` | `144` | `0` | **`0.000000`** | **`0.000000`** | `PASS` (`F_all=1` boundary exact) |
| `2` | `792` | `132` | `0.166667` | `0.166667` | `PASS` |
| `3` | `2,640` | `660` | `0.250000` | `0.250000` | `PASS` |
| `4` | `5,940` | `1,980` | `0.333333` | `0.333333` | `PASS` |
| `5` | `9,504` | `3,960` | `0.416667` | `0.416667` | `PASS` |
| `6` | `11,088` | `5,544` | `0.500000` | `0.500000` | `PASS` |
| `7` | `9,504` | `5,544` | `0.583333` | `0.583333` | `PASS` |
| `8` | `5,940` | `3,960` | `0.666667` | `0.666667` | `PASS` |
| `9` | `2,640` | `1,980` | `0.750000` | `0.750000` | `PASS` |
| `10` | `792` | `660` | `0.833333` | `0.833333` | `PASS` |
| `11` | `144` | `132` | `0.916667` | `0.916667` | `PASS` |
| `12` | `12` | `11` | `0.916667` | `0.916667` | `PASS` |

*(Note: `F_all=12` gives `11/12` because `k=11` leaves 1 holdout strictly above $T_{(11)}^{\text{cal}}$ when $T_{(12)}$ is held out. `CAL`-only plug-ins are explicitly labeled `cal_plugin_bound_diagnostic_not_deployment_guarantee` and are not conditional deployment guarantees.)*

---

## 2. Fixed-Declared-Denominator Budget Theorem (`P0-G`) & Missingness Separation (`P0-D`)

With fixed declared coordinate weights $\omega_j = 1/J$, operational cost on any subset request `req_mask` satisfies:
$$W_{\text{op}}(h, x) = \sum_{j \in \text{req\_mask} \cap \text{meas\_mask}} 2 \omega_j h_j(q, x) \;\le\; \sum_{j=1}^J 2 \omega_j b_j \;\le\; W_{\text{fit}},$$
invariantly under every coordinate availability mask. Under `observed_subset_explicit` (primary) and `strict_complete_required` (secondary), missing targets or empty requests NEVER receive score `0.0` or vacuous `True` coverage.
