# 9-Regime Neutral Simulation Benchmark & `B_SIMPLE` `0.145x` Root-Cause Diagnosis

**Data Source:** `research/challenger_neon/RESULTS.json` (`b_simple_root_cause` & `simulation_9regime`, `seed=20261205`).

---

## 1. Exact Root-Cause Diagnosis of `B_SIMPLE_QUANTILE_BOX` `0.145x` on E22-B BDF Fixture

Why did `B_SIMPLE_QUANTILE_BOX` achieve `width_ratio = 0.1450` vs `E19_INCUMBENT` on the E22-B 60-BDF fixture (`21,781.61` vs `150,237.96`, and `9,813.00` vs `150,237.96` on E23-B)? Counterfactual ablation on Fold 0 of the extracted Day-2 BDF frame (`b_simple_root_cause`) proves the exact mechanism:

1. **Near-Zero ECG Scale Denominator in Unweighted Max-Score:**
   - Under `E19` uniform scaling `c_vec`, `rr_mad` (`c_5 = 8.073e-05`) and `heart_rate_change` (`c_4 = 2.474e-04`) have tiny FIT medians compared to EEG/EDA/Resp (`c_j = 0.513–1.083`), yet massive `0.98`-to-median tail spikes: `Q_5(0.98)/c_5 = 508,676.06` (`rr_mad`) and `Q_4(0.98)/c_4 = 35,591.47` (`heart_rate_change`), vs `3.18–9.92` on all other coordinates.
   - Consequently, **`rr_mad` (`39/75`) and `heart_rate_change` (`15/75`) dominate `54/75` (`72%`) of CAL `max_j |e_{q,j}|/(sig * c_j)` draws in `E19`**, inflating Fold-0 `q_cal` to `460,092.70` (`mean_held_width = 341,712.60`).
2. **Clipped Log-Weight Amplification vs. Lagrangian `bar_sig` Weighting:**
   - `B_SIMPLE_QUANTILE_BOX` (`solve_simple_quantile_weights`, `prior_n=50.0`) assigns `w_simple = 8.5998` to both `heart_rate_change` and `rr_mad` while shrinking the other 8 coordinates to `0.5375–0.8303` (geometric mean 1), cutting `rr_mad` bottleneck frequency from `39/75` down to `5/75` and collapsing `q_cal` (`53,500.09`, Fold-0 `mean_held_width = 22,220.13`, ratio `0.0650x`).
   - By contrast, `C1_LAGRANGIAN_TAIL_BOX` weights coordinate slopes by `bar_sig_j`, and because `bar_sig[rr_mad] = 0.1067` is small relative to EEG (`0.531–0.831`), `C1` assigns `w_star[rr_mad] = 1.0204`, leaving `rr_mad` as bottleneck `29/75` times (`q_cal = 450,884.40`, Fold-0 width `236,652.25`, `0.6925x`).
3. **Counterfactual Shrinkage Toggles (Fold 0):**

| Variant | `w[rr_mad]` | `rr_mad` Argmax Count / 75 | Fold-0 `q_cal` | Fold-0 Mean Held Width | Ratio vs `E19` |
|---|---|---|---|---|---|
| `E19_uniform_c` | `1.0000` | `39` | `460,092.70` | `341,712.60` | `1.0000` |
| `C1_lagrangian` | `1.0204` | `29` | `450,884.40` | `236,652.25` | `0.6925` |
| `B_SIMPLE_eb500` (`nu=500`) | regularized | `5` | `103,728.28` | `51,808.71` | `0.1516` |
| `B_SIMPLE_eb50` (`nu=50`) | `8.5998` | `5` | `53,500.09` | `22,220.13` | `0.0650` |
| `B_SIMPLE_no_eb` (`nu=0`) | `9.0820` | `5` | `50,659.78` | `21,485.58` | `0.0629` |

---

## 2. Full 9-Regime Neutral Simulation Benchmark (`seed=20261205`, `n_fit=60, n_cal=45, n_held=70`)

Each cell reports `width_ratio_vs_e19` (`ge80 = session_fraction_formal_ge80`). No method wins everywhere; `E23B_FIT_SELECTOR` adapts strictly on FIT:

| Neutral Regime | FIT Selector Pick | `E19_INCUMBENT` | `B_SIMPLE` | `C1_LAGRANGIAN` | `C2_ADAPTIVE` | `E23B_FIT_SELECTOR` |
|---|---|---|---|---|---|---|
| **1. Homogeneous** | `P1_B_SIMPLE_QUANTILE` | `1.0000` (`0.886`) | `1.0210` (`0.957`) | `1.0060` (`0.914`) | `1.0294` (`0.971`) | `1.0210` (`0.957`) |
| **2. Heavy-tailed** ($t_{2.3}$) | `P0_E19_UNIFORM` | `1.0000` (`0.914`) | `0.9954` (`0.929`) | `1.0210` (`0.943`) | `0.9848` (`0.929`) | `1.0000` (`0.914`) |
| **3. Heterogeneous scales** | `P2_C1_LAGRANGIAN` | `1.0000` (`0.957`) | `0.9595` (`0.914`) | `0.9650` (`0.971`) | **`0.9378`** (`0.943`) | `0.9650` (`0.971`) |
| **4. Correlated residuals** | `P1_B_SIMPLE_QUANTILE` | `1.0000` (`0.900`) | `0.9964` (`0.857`) | `0.9787` (`0.843`) | **`0.9739`** (`0.943`) | `0.9964` (`0.857`) |
| **5. Tail discontinuities** (`3.2%` cliff) | `P0_E19_UNIFORM` | `1.0000` (`0.957`) | **`1.9547`** (blowup, `0.886`) | **`0.9925`** (`0.914`) | `1.1186` (`0.986`) | **`1.0000`** (`0.957`, dodges cliff) |
| **6. Sparse support** | `P0_E19_UNIFORM` | `1.0000` (`0.886`) | `1.0022` (`0.871`) | `1.0126` (`0.886`) | **`0.4234`** (`0.886`) | `1.0000` (`0.886`) |
| **7. Natural missingness** (`25%` MCAR) | `P0_E19_UNIFORM` | `1.0000` (`0.886`) | `1.0031` (`0.900`) | `1.0031` (`0.914`) | `1.0027` (`0.914`) | `1.0000` (`0.886`) |
| **8. Measurement-related missingness** | `P1_B_SIMPLE_QUANTILE` | `1.0000` (**`0.814`**) | `0.9972` (**`0.829`**) | `0.9977` (**`0.843`**) | `0.9683` (**`0.843`**) | `0.9972` (**`0.829`**) |
| **9. Near-degenerate scales** | `P1_B_SIMPLE_QUANTILE` | `1.0000` (`0.900`) | **`0.9936`** (`0.929`) | `1.0081` (`0.900`) | **`0.9706`** (`0.929`) | **`0.9936`** (`0.929`) |

**Honest Takeaways:**
- Under `Tail_discontinuities`, `B_SIMPLE` suffers a `1.9547x` inflation while `C1` stays `< 1.0` (`0.9925x`) and `E23B_FIT_SELECTOR` chooses `P0_E19_UNIFORM` (`1.000x`), avoiding the `1.95x` blowup.
- Under `Sparse_support` (noisy initial prefix calming down past $k=5$), fixed-$K=5$ arms stay at `~1.00–1.01x` while adaptive `C2` drops width to `0.4234x`.
- Under `Measurement_related_missingness` (MNAR dropout correlated with high error), **all five methods fall below `0.85` empirical `ge80` (`0.814–0.843`)**, honestly demonstrating the boundary of exchangeability under outcome-dependent dropout.
