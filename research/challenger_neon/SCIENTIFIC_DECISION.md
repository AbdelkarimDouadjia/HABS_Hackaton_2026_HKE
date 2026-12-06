# Scientific Decision — Campaigns E22, E22-B, E23-B, E24-B & E25-B (Neon / CHALLENGER_B)

## Current Decision Status

- **Mounted HABS Status (`mounted_e22b_status`, `mounted_e25b_status`):** **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**
- **E25-B Local `60+6` BDF E2E (`score_e25b --allow-fixture`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (`elapsed = 200.64s`, selected arm: **`E25B_SIMPLE_QUANTILE_CAPPED`**; resolves ALL Referee `P0-A`–`P0-H` findings; supersedes `E24-B` and `E23-B` for the mounted dispatch queue)
- **E22-B (`840b5b6f`, Fallback `JOB A`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`** (verified `P0-F = 0.0` zero outer-CAL leakage and `P0-D` non-vacuous missingness in [`E22B_P0_AUDIT.md`](./E22B_P0_AUDIT.md))
- **E23-B (`b5b25cca`, Preserved Honest Negative):** **`NEGATIVE_RESULT`** (retained intact for its `75%` `w_max` infeasibility & `9`-regime proof)

> [!IMPORTANT]
> Local synthetic `60+6` BDF fixtures validate code contracts, MILP frontier mechanics, P0-A..H witnesses, and fail-closed `score_e25b` gating. They carry **zero empirical HABS weight**; `PROMOTE_TO_CHAMPION` requires `mode == "organizer_mount"` with verified external `trusted_provenance` on the authorized HABS runner.

---

## E25-B Measured Outcomes (`RESULTS.json`, `seed = 42`, `elapsed = 200.64s`)

1. **Integrity & 6 Negative Controls (`all_passed = True`):**
   - `eye_access_violations = 0`, `sessions = 60`, `queries = 300`, `SHA256SUMS.txt` verified, `score_e25b/1` exit `0`.
   - `NC_INVERTED_CAPPED`: `useful_ge80 = 0.5833 [0.4500, 0.7000]`, `wid = 3,760.50` — cleanly defeated by both primary arms.
   - `NC_CAUSAL_PERTURBATION`: `0.0` pred & half-width diff past `k_stop`.
   - `NC_SMALL_M8_ABSTENTION`: `REFUSED_INSUFFICIENT_M_EFF` (`+inf`).
   - `NC_CAL_SELECTION_LEAKAGE`: `m_eff = 17` selection bias confirmed + 2-policy Bonferroni `+inf`.
   - `NC_FUTURE_MASK_INVARIANCE`: `hw_max_abs_diff = 0.0`, `cert_state_diff_count = 0`.
   - `NC_OUTER_CAL_PERTURBATION_FIT_INVARIANCE`: `max_abs_diff = 0.0` across `c`, `w_star`, `w_simple`, `milp_caps`, `W_fit`, `tau_stop` (eliminating `E24-B`'s `6.0799` outer-CAL drift).

2. **Head-to-Head 2-Arm Holm Family (`M = 2` on `width_ratio`, `BOOT = 1000`, `seed = 20261205`):**
   - **`E25B_SIMPLE_QUANTILE_CAPPED` (SELECTED WINNER):** `useful_ge80 = 0.9167` (`ci95 = [0.8500, 0.9833] >= 0.85` PASS), `finite_availability = 1.0000`, `worst_modality_cov = 0.9567` (`>= 0.96 - 0.02 = 0.94`), `wid = 3,621.73` vs `E19_INCUMBENT` `150,237.96` (**`width_ratio = 0.02411`**, `CI = [0.01968, 0.03044]`, `width_p_holm = 0.001998 < 0.05` — **`97.59%` width reduction**).
   - **`E25B_MILP_CAPPED_NESTED` (REJECTED HONESTLY BY P0-E):** Slashed width further to **`2,553.73`** (`width_ratio = 0.01700`), **but** overfit `FIT` (`99.90%` EEG share starving `EDA=4.63`, `Resp=3.85`), dropping held `useful_ge80` to **`0.8667` (`ci95 = [0.7667, 0.9333]`, CI LB `0.7667 < 0.85` -> FAILED P0-E!)**. Letting the strong simple baseline compete fairly in the same Holm family automatically picked the genuinely valid champion.

3. **MILP Frontier, Latency & 10-State Evidence Engine:**
   - HiGHS inverse MILP frontier (`W* = 4.122..5.390` on 18 FIT bags) covers `13–18/18` FIT bags vs `6–14/18` (`SIMPLE_QUANTILE`) and `0–5/18` (`EQUAL_MOD`).
   - Per-query online latency (`J=10`, excluding BDF extraction): `0.447 ms` median (`0.533 ms` p95) for conformal/gating stack `3..8`; `343.287 ms` median (`529.782 ms` p95) full 8-component sum; offline MILP `167.93 ms` median (`295.58 ms` p95); live `C2` causal replay `4.99 ms` (`k=1`) to `84.87 ms` (`k=10`).
   - `evidence_engine_e25b --scenario all` covers `10/10` states cleanly (`pac_certified = False` strictly preserved on Mounted E19 `47458157945` aggregate facts; `22/29/36` zero-failure PAC table enforced).
