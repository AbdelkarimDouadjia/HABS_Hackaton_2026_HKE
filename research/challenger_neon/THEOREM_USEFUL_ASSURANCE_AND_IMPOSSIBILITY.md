# Section 8–10 Theorems: Non-Monotonicity, Useful-Assurance Impossibility & Exact Finite-Sample Bounds

**Module:** `physiotrust/campaign_e23b.py`, `physiotrust/score_e23b.py`, `physiotrust/tests/test_campaign_e23b.py`  
**Code Commit (`CODE_E23B_SHA`):** `b5b25cca757268860fb9e4ce38d82320846e9fdc`

---

## 1. Non-Monotonicity Theorem & Explicit Counterexample (Width-Capped Useful Coverage)

Let $q_{\text{cal}} \in [0, +\infty]$ scale a hyperrectangle prediction region $\hat{C}_q(X_i) = \prod_{j=1}^J [\hat{Y}_{i,j} \pm q \cdot s_{i,j}]$ with finite query mean width $W_i(q) = \frac{1}{J}\sum_{j=1}^J 2 q s_{i,j}$. Define **useful coverage** at prespecified operational width cap $w_{\max} > 0$:
$$U_i(q) := \mathbf{1}\!\left\{ q < +\infty \;\wedge\; W_i(q) \le w_{\max} \;\wedge\; Y_i \in \hat{C}_q(X_i) \right\},$$
contrasted with **formal coverage** $F_i(q) := \mathbf{1}\{ Y_i \in \hat{C}_q(X_i) \}$ (which equals $1$ when $q = +\infty$).

**Theorem 1 (Failure of Monotone CRC Under Upper Width Caps):**
1. $F_i(q)$ is monotone non-decreasing in $q$ with $F_i(+\infty) = 1$, satisfying Angelopoulos et al. (`arXiv:2208.02814`) Theorem 1.
2. $U_i(q)$ is **strictly non-monotonic** in $q$ and violates the boundary condition $L_i^{\text{useful}}(q_{\max}) \le \alpha$ because $U_i(+\infty) = 0$.
3. **Executable Counterexample (`test_5_6_and_sec8_9_nonmonotonicity_and_formal_vs_useful_separation`):**
   For $s = 1$, $w_{\max} = 3.0$ ($hw \le 1.5$), and errors $e = (0.8, 1.4, 2.4)$:
   - $q = 1.0$: $F = 1/3$, $U = 1/3$ ($W = 2.0 \le 3.0$)
   - $q = 1.45$: $F = 2/3$, $U = 2/3$ ($W = 2.9 \le 3.0$)
   - $q = 2.5$: $F = 1.0$, **$U = 0.0$** ($W = 5.0 > 3.0 \implies$ `INFEASIBLE_EXCEEDS_WMAX`)
   - $q = +\infty$: $F = 1.0$, **$U = 0.0$** (`INSUFFICIENT_CAL_M_EFF`)

---

## 2. Finite Useful-Assurance Impossibility Separation

**Theorem 2 (Distribution-Free Impossibility Without Stability or Tail-Cap Bounds):**
Without restricting the residual distribution class or enforcing a FIT-frozen tail/scale regularity assumption:
1. No finite-sample distribution-free calibration rule over $m_{\text{eff}}$ exchangeable bags can simultaneously guarantee non-trivial useful coverage ($\mathbb{P}(U_i \ge 1 - \epsilon) \ge 1 - \delta$) AND bounded width $W_i \le w_{\max}$ uniformly over all heavy-tailed or unbounded error laws. Any distribution-free procedure achieving exact formal assurance $\ge 1 - \delta$ must allow $q_{\text{cal}} \to +\infty$ (or arbitrarily wide finite intervals exceeding $w_{\max}$) on heavy-tailed laws or $m_{\text{eff}} < \lceil 1/\delta \rceil - 1$.
2. Consequently, any rigorous conformal system **must separate formal coverage, finite coverage, and useful coverage**:
   - `formal_coverage`: fraction formally covered ($+\infty$ counts as formally covered, never useful).
   - `finite_coverage`: fraction covered conditioned on issuing a finite certificate within $w_{\max}$.
   - `useful_coverage`: unconditional fraction BOTH formally covered AND within $w_{\max}$ (`+inf` and `INFEASIBLE_EXCEEDS_WMAX` count as `0`), satisfying exact conservation `useful_coverage_rate + statistical_miscoverage_rate + measurement_or_inf_abstention_rate == 1.0`.

---

## 3. 7-Property Separation Table

| Property | Formal Conformal (`q_cal` rank) | Monotone CRC (`arXiv:2208.02814`) | Width-Capped Useful Assurance (`E23B_USEFUL_CERT`) |
|---|---|---|---|
| **Monotonicity in $q$** | Holds (non-decreasing) | Required | **Fails** (rises then collapses to $0$ above $w_{\max}$) |
| **Boundary Value ($q = +\infty$)** | $1.0$ coverage / $0.0$ loss | Required $\le \alpha$ | **$0.0$ useful coverage / $1.0$ loss** |
| **Selective Abstention Accounting** | Masked unless audited | Not separated | Separated (`INSUFFICIENT_CAL_M_EFF` vs `INFEASIBLE_EXCEEDS_WMAX`) |
| **Participant-Bag $m_{\text{eff}}$ Floor ($\delta=0.10$)** | $m_{\text{eff}} \ge 9$ | Exchangeable units | $m_{\text{eff}} \ge 9$ (single FIT-selected policy) |
| **Within-Session Dependence** | Exact via bag summary $T_i$ | Fails row-level | Exact via participant-deduplicated bag rank |
| **Width Cap Coupling** | Absent | Violates monotonicity | Explicitly tracked (`wmax_useful_event_rate`, `wmax_infeasibility_rate`) |
| **Conservation Identity** | Not enforced | Loss expectation only | `useful + stat_miscov + abst == 1.0` (exact) |

---

## 4. Corrected Section 10 Math (Conformal Rank vs. LTT on HABS Fold Sizes)

| Selection / Calibration Method | Min $m_{\text{eff}}$ Rule | `any-finite` `[29, 27, 30, 26]` Passes | `complete-required` `[19, 21, 23, 17]` Passes |
|---|---|---|---|
| **E23-B FIT-Only Selection + Single CAL Rank ($\delta=0.10$)** | $m_{\text{eff}} \ge \mathbf{9}$ | **`4/4`** | **`4/4`** |
| **2-Policy CAL Bonferroni Rank ($\delta/2=0.05$)** | $m_{\text{eff}} \ge \mathbf{19}$ | **`4/4`** | **`3/4`** (`17` fails $\implies +\infty$) |
| **3-Policy CAL Bonferroni Rank ($\delta/3=0.0333$)** | $m_{\text{eff}} \ge \mathbf{29}$ | **`2/4`** (`29, 30` pass; `27, 26` fail) | **`0/4`** |
| **Zero-Error LTT Binomial ($r_0=0.10, \alpha=0.10$)** | $m \ge \mathbf{22}$ | **`4/4`** ($0.90^{26}=0.06461$) | **`1/4`** (`23` only; $0.90^{17}=0.16677$) |
| **Zero-Error LTT Binomial ($r_0=0.10, \alpha=0.05$)** | $m \ge \mathbf{29}$ | **`2/4`** ($0.90^{29}=0.04710$) | **`0/4`** |
| **Zero-Error LTT Binomial ($r_0=0.10, \alpha=0.025$)** | $m \ge \mathbf{36}$ | **`0/4`** | **`0/4`** |

Exact zero-error binomial thresholds verified in `test_sec10_exact_meff_and_ltt_math`:
- $0.90^{17} = 0.166771817$, $0.90^{26} = 0.064610819$, $0.90^{29} = 0.047101287$.
- $\min\{m : 0.90^m \le \alpha\}$ equals **$22$** ($\alpha=0.10$: $0.90^{21}=0.10942 > 0.10$, $0.90^{22}=0.09848$), **$29$** ($\alpha=0.05$: $0.90^{28}=0.05233$, $0.90^{29}=0.04710$), and **$36$** ($\alpha=0.025$: $0.90^{35}=0.02503$, $0.90^{36}=0.02253$).
