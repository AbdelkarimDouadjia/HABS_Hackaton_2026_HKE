# Scientific Decision — Campaigns E22-B & E23-B (Neon / CHALLENGER_B)

## Current Decision Status

- **Mounted HABS Status (`mounted_e22b_status`, `mounted_e23b_status`):** **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**
- **E22-B Local 60-BDF E2E (`score_e22b --allow-fixture`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (selected arm: `C1_LAGRANGIAN_TAIL_BOX`; `PHASE2_CLEAR_E22B` at `ac9fe519d0d923fc72fbe7a8f1822f4250c73179`)
- **E23-B Local 60-BDF E2E (`score_e23b --allow-fixture`):** **`NEGATIVE_RESULT`** (honest validity CI lower-bound & `w_max` infeasibility outcome; `status = "scored"`, `0` technical problems)

> [!IMPORTANT]
> Local synthetic BDF fixtures verify software contracts, theorems, `B_SIMPLE` root causes, 9-regime tradeoffs, and fail-closed `score_e22b`/`score_e23b` logic. They carry zero empirical HABS weight; mounted promotion requires `mode == "organizer_mount"` with external `trusted_provenance` on the authorized HABS runner.

## E23-B Measured Outcomes (`RESULTS.json`)

### 1. Local 60 Day-2 + 6 Day-1 BDF Run (`campaign_e23b`, `seed=42`, `elapsed=344.922s`)
- **Integrity & NCs:** `job_status = "completed"`, `eye_access_violations = 0`, `sessions = 60`, `queries = 300`, `stage_a_query_key_parity = True`, `SHA256SUMS.txt` verified (`0` errors), all **4** NCs passed (`NC_INVERTED`, `NC_CAUSAL`, `NC_SMALL_M8`, `NC_CAL_SELECTION_LEAKAGE`).
- **3-Way FIT Selector (`E23B_FIT_SELECTOR`):** Selected `P1_B_SIMPLE_QUANTILE` on Folds `0, 2` and `P3_C2_ADAPTIVE` on Folds `1, 3` strictly inside `FIT` (`0.0` CAL/HELD leakage), cutting mean width from `150,237.96` (`E19_INCUMBENT`) down to **`10,455.17`** (`width_ratio = 0.0696`, `width_p_holm = 0.0020 < 0.05`). However, `session_fraction_formal_ge80 = 0.9000` with `ci95 = [0.8167, 0.9667]` (**`CI LB < 0.85`** at `N=60`), triggering an honest **`NEGATIVE_RESULT`** under the pre-frozen E23-B gate.
- **Width-Capped Certificate (`E23B_USEFUL_CERT`):** Transparently separated `formal_coverage = 0.9267`, `finite_coverage = 0.8000`, `useful_coverage = 0.2000`, `wmax_infeasibility_rate = 0.7500`, and `session_fraction_useful_ge80 = 0.1667` (`w_max` cap intentionally withheld 75% of queries as `INFEASIBLE_EXCEEDS_WMAX`).
- **Reference Comparators (`E22-B` preserved):** `C1` `wid = 105,570.50`, `C2` `wid = 90,963.53`, `B_SIMPLE` `wid = 9,813.00`, `NC_INVERTED` `wid = 537,317.49`.

### 2. `B_SIMPLE` Root Cause & 9-Regime Neutral Benchmark
- **Root Cause (`b_simple_root_cause`):** Near-zero ECG median scales (`rr_mad c_5 = 8.07e-05`, `heart_rate_change c_4 = 2.47e-04`) caused `54/75` max-score bottlenecks in `E19` (`q_cal = 460,092.70`); `B_SIMPLE` upweighted ECG to `w_simple = 8.600`, collapsing Fold-0 width to `22,220.13` (`0.0650x`).
- **9-Regime Tradeoffs (`simulation_9regime`):** `C2` won `Sparse_support` (`0.4234x`); `B_SIMPLE` blew up `1.9547x` on `Tail_discontinuities` while `E23B_FIT_SELECTOR` chose `P0_E19_UNIFORM` (`1.000x`); all methods dropped below `0.85` `ge80` under `Measurement_related_missingness` (`0.814–0.843`).

### 3. Minimum Sufficient Evidence Engine (`evidence_engine_demo`) & Mounted Baselines
- `python -m physiotrust.evidence_engine_demo --scenario all` cleanly rendered all 6 operational states over aggregate E19 (`47458157945`: `109` sessions, `4,195` queries, `ge80=0.9083`) / E20 (`47460183328`: `203` PIDs, `+0.00015`) facts and labeled synthetic inputs.
