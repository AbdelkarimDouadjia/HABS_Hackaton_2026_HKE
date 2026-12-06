# Scientific Decision — Campaigns E22, E22-B, E23-B & E24-B (Neon / CHALLENGER_B)

## Current Decision Status

- **Mounted HABS Status (`mounted_e22b_status`, `mounted_e23b_status`, `mounted_e24b_status`):** **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**
- **E24-B Local `60+6` BDF E2E (`score_e24b --allow-fixture`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (selected arm: **`E24B_CAPPED_NESTED`**; both primary Holm arms **`E24B_CAPPED_NESTED`** and **`E24B_FIT_SELECTOR_CAPPED`** passed all gates cleanly; fixes all Referee P0 `6.1`–`6.7` findings)
- **E23-B Local `60+6` BDF E2E (`score_e23b --allow-fixture`, superseded for mounted queue):** **`NEGATIVE_RESULT`** (preserved intact in git history; documented why post-hoc `w_max` filtering caused `75%` infeasibility and why `N=60` CI LB `0.8167 < 0.85` refused promotion)
- **E22-B Local `60+6` BDF E2E (`score_e22b --allow-fixture`, intact fallback):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (`C1_LAGRANGIAN_TAIL_BOX`, `PHASE2_CLEAR_E22B` at `ac9fe519d0d923fc72fbe7a8f1822f4250c73179`)

> [!IMPORTANT]
> Local synthetic BDF fixtures verify software contracts, P0 witnesses (`6.1`–`6.7`), `min(k, F)/(m+1)` theorems, `w_max` sweeps, and fail-closed `score_e24b` logic. They carry zero empirical HABS weight; mounted promotion (`PROMOTE_TO_CHAMPION`) requires `mode == "organizer_mount"` with verified external `trusted_provenance` on the authorized HABS runner.

---

## E24-B Measured Outcomes (`RESULTS.json`, `seed = 42`, `elapsed = 336.329s`)

### 1. Local `60` Day-2 + `6` Day-1 BDF End-to-End Run (`campaign_e24b` + `score_e24b`)
- **Integrity & Causality:** `job_status = "completed"`, `eye_access_violations = 0`, `sessions = 60`, `queries = 300`, `stage_a_query_key_parity = True`, `SHA256SUMS.txt` verified (`0` errors), all **5** negative controls passed (`NC_INVERTED_TAIL_WEIGHTS`, `NC_CAUSAL_PERTURBATION` `0.0` diff, `NC_SMALL_M8_ABSTENTION` `+inf`, `NC_CAL_SELECTION_LEAKAGE`, `NC_FUTURE_MASK_INVARIANCE` `0.0` diff).
- **Primary Holm Family (`M = 2` on `width_ratio`, `BOOT = 1000`, `seed = 20261205`):**
  - **`E24B_CAPPED_NESTED` (selected):** `session_fraction_formal_ge80 = session_fraction_useful_ge80 = 0.9167` (`ci95 = [0.8500, 0.9833]`, LB `>= 0.85`), `finite_availability = 1.0000`, `worst_modality_cov = 0.9500` (`>= 0.9600 - 0.02 = 0.94`), `wid = 3,522.17` vs `E19_INCUMBENT` `150,237.96` (**`width_ratio = 0.023444`**, `CI = [0.01922, 0.02949]`, `width_p_holm = 0.001998 < 0.05` — **97.66% width reduction**), `selective_refusal_flag = False`, `query_selective_refusal_flag = False`.
  - **`E24B_FIT_SELECTOR_CAPPED`:** `useful_ge80 = 0.9167` (`[0.8500, 0.9833]`), `finite_availability = 1.0000`, `worst_modality_cov = 0.9500`, `wid = 3,526.63` (**`width_ratio = 0.023474`**, `CI = [0.01926, 0.02953]`, `width_p_holm = 0.001998`). Folds `0, 2, 3` (`inner F=9, 9, 8 < 10`) cleanly disqualified `+\infty` inner-CV candidates under P0 `6.5` (`genuinely_infinite_scores`) and fell back to `P2_C1_CAPPED`; Fold `1` selected `P1_B_SIMPLE_CAPPED`.
- **Diagnostic & Reference Comparators (outside primary Holm family):**
  - `E19_INCUMBENT`: `wid = 150,237.96`, `useful_ge80 = 0.9333` (`[0.8667, 0.9833]`).
  - `B_SIMPLE_QUANTILE_BOX`: `wid = 9,813.00`, `useful_ge80 = 0.9333` — `E24B_CAPPED_NESTED` cuts width a further **`64.11%`** below `B_SIMPLE` (`ratio = 0.3589`, `CI = [0.2945, 0.4504]`).
  - `E24B_DISCARD_CAP`: `formal_ge80 = 0.9333`, **`useful_ge80 = 0.4500`** (`[0.3329, 0.5667]`), `finite_avail = 0.5000`, `selective_refusal_flag = True` (`valid_clusters = 30/60`) — directly witnessing the selective-refusal failure mode eliminated by `E24B_CAPPED_NESTED`.
  - `E24B_SATURATION_CMAX`: `wid = 3,639.25`, `useful_ge80 = 0.9500` (`[0.8833, 1.0000]`).
  - `NC_INVERTED_TAIL_WEIGHTS`: `wid = 537,317.49` (`ratio = 3.5764x` vs E19, `[2.8469, 4.5846]`, `p_raw = 1.0`).

### 2. Theorem Witness (`min(k, F)/(m+1)`) & 8-State Evidence Engine
- All 9 discrete edge cases + `Uniform[0, L]` Monte Carlo (`n_mc = 1000, p_inf = 0.08, m = 19`) confirmed `E24B_CAPPED_NESTED = 0.8590 >= 1 - delta - p_inf = 0.8200` (mean `min(k, F)/(m+1) = 0.8619`) vs `E24B_DISCARD_CAP = 0.4360`.
- `evidence_engine_neon --scenario all` covered all `8/8` operational states cleanly (`all_8_states_covered = True`) grounded in verified mounted E19 (`47458157945`: `109` sessions, `ge80 = 0.9083`) and E20 (`47460183328`: `203` PIDs, `+0.00015`) aggregates.
