# MILP Feasibility Frontier & Matched-Budget Comparison — E25-B (Sections 12, 13 & 14)

**Module:** [`physiotrust/milp_frontier_e25b.py`](../../physiotrust/milp_frontier_e25b.py) (`scipy.optimize.milp` HiGHS)

---

## 1. Exact Inverse Feasibility Frontier $W^*(B)$ on `FIT` Bags (`n_bags = 18`, `observed_subset_explicit`)

At each target bag count $B \in \{9, 13, 14, 16, 17, 18\}$, `solve_inverse_min_budget_milp` solves for the minimum declared budget $W^*(B) = 2 \sum_{j=1}^{10} \omega_j b_j$ ($\omega_j = 1/10$), then evaluates all **6 matched-budget allocators** at identical declared budget $W^*(B)$:

| Target $B$ / `18` (`frac`) | $W^*(B)$ | HiGHS Status (`time_s`) | `MILP_OPT` Bags | `SIMPLE_QUANTILE` Bags | `LAGRANGIAN` Bags | `EQUAL_COORD` Bags | `EQUAL_MOD` Bags | `INVERTED_WEIGHT` Bags | `MILP_OPT` Modality Budget Shares (`EEG` / `ECG` / `EDA` / `Resp`) |
|---|---|---|---|---|---|---|---|---|---|
| `9` (`0.50`) | `4.122` | `time_or_iter_limit` (`15.02s`) | **`9`** | `1` | `2` | `2` | `0` | `2` | `37.3% / 18.1% / 18.8% / 25.8%` |
| `13` (`0.72`) | `4.401` | `optimal` (`10.51s`) | **`13`** | `6` | `4` | `5` | `0` | `3` | `35.6% / 17.0% / 23.2% / 24.2%` |
| `14` (`0.78`) | `4.569` | `optimal` (`13.05s`) | **`13`** *(14 prior to `1e-12` clamp)* | `8` | `11` | `6` | `0` | `3` | `36.4% / 16.9% / 23.5% / 23.2%` |
| `16` (`0.89`) | `4.798` | `optimal` (`6.11s`) | **`16`** | `12` | `11` | `9` | `1` | `3` | `37.9% / 16.1% / 23.2% / 22.8%` |
| `17` (`0.94`) | `5.095` | `optimal` (`3.67s`) | **`17`** | `13` | `13` | `11` | `4` | `5` | `39.7% / 15.0% / 21.8% / 23.5%` |
| `18` (`1.00`) | `5.390` | `optimal` (`0.07s`) | **`18`** | `14` | `13` | `12` | `5` | `8` | `38.5% / 14.8% / 20.6% / 26.1%` |

---

## 2. Out-of-Sample `60+6` BDF Matched-Budget Benchmark (`W_fit = 3,226.57` on Fold 0)

When `E25B_MILP_CAPPED_NESTED` solves the forward MILP inside `FIT` (`30/30` bags, `budget_used = 3,226.57`) and competes head-to-head against **`E25B_SIMPLE_QUANTILE_CAPPED`** inside `PRIMARY_HOLM_ARMS` on `60` held-out Day-2 BDF participants:

| Arm (all capped arms share `W_fit` per fold) | `useful_ge80` (`95%` CI) | `finite_avail` | `worst_mod_cov` (`E19=0.9600`) | Held `wid` (`width_ratio` vs `E19`) | Modality Width Breakdown (`EEG` / `ECG` / `EDA` / `Resp`) | Holm Outcome (`M=2`) |
|---|---|---|---|---|---|---|
| `E19_INCUMBENT` (uncapped ref) | `0.9333 [0.8667, 0.9833]` | `1.0000` | `0.9600` | `150,237.96` (`1.0000x`) | `263,564 / 24.92 / 80,963 / 143,073` | Baseline |
| `B_SIMPLE_UNCAPPED` | `0.9333 [0.8667, 0.9833]` | `1.0000` | `0.9600` | `9,813.00` (`0.06532x`) | `16,473 / 24.92 / 7,152 / 8,942` | Diagnostic |
| **`E25B_SIMPLE_QUANTILE_CAPPED`** | **`0.9167 [0.8500, 0.9833]`** | **`1.0000`** | **`0.9567`** | **`3,621.73` (`0.02411x`)** | `5,766 / 6.06 / 2,896 / 3,673` | **WINNER (`width_p_holm=0.001998`)** |
| `LAGRANGIAN_CAPPED` | `0.9167 [0.8500, 0.9833]` | `1.0000` | `0.9500` | `3,601.87` (`0.02397x`) | `5,378 / 4.23 / 3,714 / 3,535` | Diagnostic |
| **`E25B_MILP_CAPPED_NESTED`** | `0.8667 [0.7667, 0.9333]` | `1.0000` | `0.9733` | **`2,553.73` (`0.01700x`)** | `6,376 / 7.80 / 4.63 / 3.85` | **REJECTED (`useful CI LB 0.7667 < 0.85`)** |
| `SATURATION_MILP_CMAX` | `0.8667 [0.7667, 0.9333]` | `1.0000` | `0.9733` | `2,553.73` (`0.01700x`) | `6,376 / 7.80 / 4.63 / 3.85` | Diagnostic |
| `EQUAL_COORD_CAPPED` | `0.9500 [0.8833, 1.0000]` | `1.0000` | `0.9667` | `9.03` (`6.01e-5x`) | `8.17 / 13.24 / 7.44 / 8.13` | Diagnostic |
| `EQUAL_MOD_CAPPED` | `0.9833 [0.9500, 1.0000]` | `1.0000` | `0.9950` | `10.65` (`7.09e-5x`) | `5.91 / 18.76 / 10.96 / 11.72` | Diagnostic |
| `NC_INVERTED_CAPPED` | `0.5833 [0.4500, 0.7000]` | `1.0000` | `0.8567` | `3,760.50` (`0.02503x`) | `6,734 / 0.07 / 1,270 / 4,064` | **Negative Control Beaten (`wid` & `cov`)** |

**Key Scientific Insight:** Exact HiGHS `MILP_OPT` dominates in-sample `FIT` feasibility (`18/18` vs `14/18` at `W=5.39`), **but** on multi-scale physiological residuals (`Fold 0` `W_fit=3,226.57`), unconstrained `MILP_OPT` concentrated **`99.90%`** of its budget in `EEG` and squeezed `EDA` (`4.63`) and `Respiration` (`3.85`) down to zero-slack FIT boundaries, dropping held `useful_ge80` to `0.8667` (`CI LB = 0.7667 < 0.85`). Letting the strongest simple capped method (`E25B_SIMPLE_QUANTILE_CAPPED`) compete inside the 2-arm Holm family selected the genuinely valid winner (`0.9167 [0.8500, 0.9833]`, `-97.59%` width vs `E19`). Meanwhile, `EQUAL_COORD_CAPPED` and `EQUAL_MOD_CAPPED` benefited cleanly from `W_fit` (`3,226.57`) providing generous cap headroom (`1,613`) scaled down inside `CAL` (`q_cal ~ 0.005`), revealing a clear follow-up candidate for tighter regimes.
