# Technical Defense Guide — PhysioTrust Neon (E24-B / CHALLENGER_B)

Concise, mathematically grounded jury Q&A defense covering every subtle design decision, negative result, and audit finding across `E22-B`, `E23-B`, and `E24-B`.

---

## 1. Defending P0 Findings `6.1`–`6.7` (Why E23-B Was Held & How E24-B Fixed Every Finding)

- **Why didn't you sweep E23-B's bugs under the rug?** Because `Hackathon_Guidelines.pdf` explicitly values honest failure diagnostics, and our fail-closed audit discovered 7 concrete defects (`6.1`–`6.7`) in E23-B while verifying frozen `E22-B` (`840b5b6f`) clean on `6.1`–`6.3`. We preserved `E23-B` (`b5b25cca`) intact in git history as an honest negative result and built `E24-B` (`53737fca`) to resolve all 7 findings with executable witnesses:
  - **6.1 (Unit Consistency):** `E23-B` compared raw `err` against `half * units` (`5/5` false coverage at `err=1.5, sigma=1.0, units=2.0`). `E24-B` converts `u_e = err * units` identically to `h_j` across `formal_cell`, `useful_cell`, `isc`, `mae`, and `R(x, y)` (`0/5` false coverage, matching `E22-B`).
  - **6.2 (Aggregation Parity):** Unequal participant bag sizes distort pooled averages (`P0` with `1` query `sigma=0.5` + `P1` with `3` queries `sigma=4.5` gives `wid_participant_balanced = 5.0` vs `wid_query_pooled = 7.0`). `E24-B` emits all three (`participant_balanced`, `query_pooled`, `coordinate_balanced`) explicitly.
  - **6.3 (Fail-Closed Scoring):** `score_e24b.py` (`score_e24b/1`) recomputes every ratio, bootstrap CI, Holm p-value, advancement gate, and final `decision` from raw receipt arrays, rejecting tampered `passed_all=True`, `bool`-as-numeric, `NaN`, or missing provenance fields with `status="refused"` (`NO_GO_TECHNICAL`).
  - **6.4 (Prediction-Time Eligibility):** `h_j(q, x)` and `req_mask` depend **only** on prediction-time positive finite `s_j(x)`, never on future `np.isfinite(err)`. `NC_FUTURE_MASK_INVARIANCE` verifies `hw_max_abs_diff = 0.0` and `cert_state_diff_count = 0`.
  - **6.5 (Honest Inner-Calibration `+inf`):** `E24B_FIT_SELECTOR_CAPPED` never deletes `+inf` to substitute an empirical quantile; it separates `insufficient_inner_cal` (`m_eff < 9`) from `genuinely_infinite_scores` (`F < k_inner`). On the 60-BDF fixture, Folds `0, 2, 3` (`inner F = 9, 9, 8 < 10`) cleanly disqualified `+inf` candidates and fell back to `P2_C1_CAPPED`.
  - **6.6 (Selective Refusal Transparency):** Dual `matched_population_audit` (participant level) and `query_level_matched_audit` (query level + coordinate availability deltas) plus `E24B_DISCARD_CAP` expose refusal gaming (`E24B_DISCARD_CAP` triggers `selective_refusal_flag = True`, `valid_clusters = 30/60`, `useful_ge80 = 0.4500`).
  - **6.7 (Locked Primary Holm Endpoint):** Only `width_ratio` across the `M = 2` primary arms (`E24B_CAPPED_NESTED`, `E24B_FIT_SELECTOR_CAPPED`) enters Holm gating (`width_p_holm = 0.001998 < 0.05`); `isc_ratio` is strictly `exploratory_only: True`.

---

## 2. Defending the `B_SIMPLE` Findings (`0.145x` / `0.065x` vs. `1.9547x` Tail Cliff)

- **Question:** *"If simple quantile scaling `B_SIMPLE` (`Q_j(0.98)/c_j`) cut E19 width to `0.145x` (`21.8k`) on E22-B and `0.065x` (`9.8k`) on E24-B, why wasn't `B_SIMPLE` enough?"*
- **Defense:**
  1. **Root Cause Counterfactual (`RESULTS.json: b_simple_root_cause`):** In E19's unweighted max-score, near-zero ECG scale medians (`rr_mad` `c_5 = 8.073e-05`, `heart_rate_change` `c_4 = 2.474e-04`) have massive `0.98`-to-median ratios (`Q_5(0.98)/c_5 = 508,676`), causing ECG coordinates to win `54/75` (`72%`) of Fold-0 CAL max-scores and inflate `q_cal` to `460,092.70`. Upscaling `rr_mad` (`w=8.60`) fixes that artifact on the BDF fixture (`5/75` wins, `0.0650x` on Fold 0), whereas `C1` weighted slopes by `bar_sig_j` (`bar_sig[rr_mad] = 0.1067`), leaving `rr_mad` dominant (`29/75`).
  2. **Catastrophic Cliff Vulnerability:** In our 9-regime neutral benchmark (`Tail_discontinuities`, `3.2%` cliff past `0.98`), `B_SIMPLE` explodes to **`1.9547x`** width vs `E19` because `Q_j(0.98)` is blind to spikes above the `98th` percentile, whereas `C1` stays `< 1.0` (`0.9925x`) and `E23B_FIT_SELECTOR` avoids the cliff (`1.0000x`).
  3. **E24-B Strictly Dominates `B_SIMPLE`:** On the 60+6 BDF fixture, `E24B_CAPPED_NESTED` cuts mean width a further **`64.11%` below `B_SIMPLE`** (`3,522.17` vs `9,813.00`, `ratio = 0.3589`, `CI = [0.2945, 0.4504]`, `p_raw = 0.000999`).

---

## 3. Defending `formal != useful` & Non-Monotonicity

- **Question:** *"Why couldn't you just run standard Conformal Risk Control (CRC) with an upper width cap `w_max`?"*
- **Defense:** CRC (`arXiv:2208.02814`) requires loss monotonicity and boundary feasibility `L_i(q_max) <= alpha`. Under width cap `w_max`, useful coverage `U(q) = 1{q < +inf and W(q) <= w_max and Y in C_q}` is **non-monotonic**: as `q` grows past `w_max / (2s)`, `W(q)` exceeds `w_max` and `U(q)` drops to `0` (`U(+inf) = 0`). Our Theorem 1 counterexample (`s=1, w_max=3.0, e=(0.8, 1.4, 2.4)`) shows `U(1.45) = 2/3 -> U(2.5) = 0.0` while `F(2.5) = 1.0`. On 60 BDFs, E23-B's post-hoc filtering achieved `formal_coverage = 0.9267` while delivering only **`useful_coverage = 0.2000`** (`75%` infeasible). Every conformal report must enforce `useful + stat_miscov + abstention == 1.0`.

---

## 4. Defending `m_eff`, LTT Power (`22/29/36`), and the Conditional `min(k, F)/(m+1)` Bound

- **Question:** *"Why keep model/weight/cap selection strictly in `FIT` (`m_eff >= 9`) instead of running LTT or Bonferroni on `CAL`, and how does `min(k, F)/(m+1)` prevent refusal collapse?"*
- **Defense:**
  1. **HABS Sample-Size Math:** Mounted E19 fold calibration counts are `[29, 27, 30, 26]` (any-finite) and `[19, 21, 23, 17]` (complete-required). Zero-error binomial LTT (`0.90^m <= alpha`) requires `m >= 22` (`alpha=0.10`), `29` (`0.05`), `36` (`0.025`), failing `3/4` to `4/4` complete folds (`0.90^17 = 0.16677`), while 3-policy CAL Bonferroni (`m >= 29`) fails `4/4` complete folds. Single FIT-selected marginal rank needs only **`m_eff >= 9`** (`4/4` on both!), while `evidence_engine_neon.py` explicitly distinguishes marginal rank (`m >= 9`) from PAC RCPS (`m >= 22`) so users never confuse the two.
  2. **Conditional Saturation Guarantee (`min(k, F)/(m+1)`):** Under `E24B_DISCARD_CAP`, whenever `F < k` (e.g., `w_max = 4.8` with `F = 3/45` or `w_max = 6.0` with `F = 36/45`), discarding calibration yields `0.0000` useful coverage. By saturating at `Q = C_max` (`h_j = b_j`) whenever `1 <= F < k`, `E24B_CAPPED_NESTED` guarantees `>= 1 - delta - P(T_new = +inf)` unconditionally and `>= min(k, F)/(m + 1)` conditionally (verified across all 9 edge cases and `Uniform[0, L]` MC: `0.8590 >= 0.8200` vs Discard `0.4360`).

---

## 5. Defending Honest Boundaries (Mounted Queue & MNAR Missingness)

- **If asked *"Does this mean you beat HABS on the real dataset?"*:** **No — not yet.** Mounted E19 (`109` sessions) and E20 (`203` PIDs) are empirically validated, whereas `E24-B` and `E22-B` are currently **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**. Our local 60+6 BDF experiments verify software correctness, P0 `6.1`–`6.7` witnesses, and finite-sample theorems, and carry zero empirical HABS weight until executed on the authorized runner (`origin/main = 327ff800`, `0` collisions).
- **If asked *"When does E24-B fail?"*:** Under **MNAR measurement-related missingness** (Regime 8), where dropout probability increases with error magnitude, all 5 conformal methods drop to `0.814–0.843` session `ge80` (`< 0.85`), marking the exact boundary where exchangeability fails without propensity weighting.
