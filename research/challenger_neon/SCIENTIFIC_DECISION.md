# Scientific Decision — E22-B (Neon / CHALLENGER_B)

## Current Decision Status

- **Mounted HABS Decision (`mounted_e22b_status`):** **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**
- **Phase 1 Technical Sign-Off:** **`GO_TECHNICAL_E22B`** at `CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`
- **Local Synthetic BDF End-to-End Decision (`score_e22b --allow-fixture`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`**
- **Selected Arm (under frozen fallback rules):** **`C1_LAGRANGIAN_TAIL_BOX`**

> [!IMPORTANT]
> Local synthetic BDF fixtures verify software mechanics, Findings 3.1–3.6 invariants, FIT-only isolation, causal prefix invariance, Holm-Bonferroni gating, `SHA256SUMS.txt` verification, and fail-closed `score_e22b` decision logic. They carry **zero empirical HABS weight** and cannot trigger `PROMOTE_TO_CHAMPION`, which requires `mode == "organizer_mount"` with externally verified `trusted_provenance` and exact `incumbent_e19_parity_check` on the authorized HABS runner.

## Evidence Summary (`RESULTS.json`)

### 1. Local Multi-Participant Day-1 + Day-2 Synthetic BDF Run (`seed=42`, `60` Day-2 + `6` Day-1 BDFs)
- **Extraction & Parity:** `job_status = "completed"`, `eye_access_violations = 0`, `sessions_by_day = {"1": 6, "2": 60}`, `sessions = 60`, `queries = 300`, `query_key_sha256 = "6e337fdca084a08556c01e86d3e87d7da7ce255325c44404511b08c9e86fe608"`, `stage_a_query_key_parity = True`, `SHA256SUMS.txt` verified (`0` errors).
- **`E19_INCUMBENT`:** `session_fraction_ge80_rate = 0.9333` (`ci95 = [0.8667, 0.9833]`), `wid = 150,237.96`, `isc = 150,238.13`, `worst_modality_cov = 0.9600`, `finite_availability = 1.0`, `mean_usable_support = 5.00`, `min_m_eff = 15`.
- **`C1_LAGRANGIAN_TAIL_BOX` (ADVANCES locally):** `session_fraction_ge80_rate = 0.9333` (`ci95 = [0.8667, 0.9833]`), `wid = 113,128.04` (`width_ratio = 0.7530 [0.6798, 0.8336]`, `isc_ratio = 0.7530 [0.6798, 0.8336]`), `p_arm_holm = 0.0040 < 0.05` (`holm_rejected = True`), `tier = "confidence_supported_ge_15pct"`, `binom p_vs_0p85 = 6.7257e-05`, `worst_modality_cov = 0.9600`, `common_finite = 60/60`, `stricter_no_selective_refusal = True`, `passed_all = True`.
- **`C2_ADAPTIVE_TAIL_ASSURED` (FALLS BACK locally):** `mean_nominal_slots_consumed = 4.55`, `mean_usable_support = 4.55 < 5.0`, `wid = 99,405.42` (`width_ratio = 0.6617 [0.5912, 0.7436]`, `p_arm_holm = 0.0040`), `worst_modality_cov = 0.9650`, `session_fraction_ge80_rate = 0.9000`, **but `ci95 = [0.8167, 0.9667]` (`CI LB < 0.85` at `N=60`)**. Per `FREEZE_E22B.md` §5, `C2` fails the validity lower bound and falls back cleanly to `C1_LAGRANGIAN_TAIL_BOX`.
- **`B_SIMPLE_QUANTILE_BOX` (Diagnostic Prior Art Outside Holm):** On unclipped Gaussian synthetic BDF noise, `wid = 21,781.61` (`0.1450x` vs `E19`, `C1_vs_B_SIMPLE = 5.1937x`) where `C1` keeps empirical-Bayes `gamma_reg` shrinkage toward uniform `0.02`.
- **Negative Controls:** All 3 passed (`NC_INVERTED_TAIL_WEIGHTS` `wid = 375,582.40`, `width_ratio = 2.4999`; `NC_CAUSAL_PERTURBATION` `k_stop = 3`, `k_stop_diff = 0`, `pred_max_abs_diff = 0.0`, `half_width_max_abs_diff = 0.0`; `NC_SMALL_M8_ABSTENTION` `is_infinite = True` at `m_eff = 8`).

### 2. Standalone Heterogeneous Skewed-Cliff Benchmark (`seed=20261205`, `n_fit=60, n_cal=45, n_held=80`)
- Under a `3.2%` EDA tail cliff right past `0.968`, prior-art uniform-quantile balancing (`B_SIMPLE_QUANTILE_BOX`, `alpha=0.02`) hits the cliff and inflates width to **`5.5458`** (`1.5814x` vs `E19` `3.5068`, `isc = 9.1359`).
- `C1_LAGRANGIAN_TAIL_BOX` shifts `alpha_eda -> 0.06` past the cliff, cutting width to **`3.2599`** (**`0.5878x` vs `B_SIMPLE_QUANTILE_BOX`**, `-41.2%`, `tier = confidence_supported_ge_15pct`, `binom p = 8.27e-25`, and `0.9296x` vs `E19`) while lifting `eda_cov` from `0.9659` to `0.9773` and `worst_modality_cov` from `0.9659` to `0.9679`.
- `C2_ADAPTIVE_TAIL_ASSURED` (`mean_usable_support = 4.69`) achieves `session_fraction_ge80_rate = 0.9500 [0.9000, 0.9875]` and **`wid = 2.9112`** (`0.8302x` vs `E19`, `ci = [0.7420, 0.9254]`, `tier = point_ge_15pct_and_ci_lt_1p0_insufficient_precision_for_15pct`).
- `NC_INVERTED_TAIL_WEIGHTS` degrades width to `4.3633` (`1.2442x` vs `E19`).

### 3. Prior Mounted Baseline Reference (`MOUNTED_E19_REFERENCE`, Preserved Untouched)
- **E19 (`47458157945`, `cpu`, `786.807s`):** `109` sessions, `4,195` queries, `85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`, `cal_effective_participants_by_fold = [29, 27, 30, 26]`, `session_fraction_ge80_rate = 0.9083`, `wid = 10.0777`, `isc = 10.9134`, `worst_modality_cov = 0.9409`.
- **E20 (`47460183328`, `cuda`, `1299.682s`):** `practical_gain_excluded` (`203` PIDs, `252` videos, `T3 - T2 = +0.00015 [-0.00469, +0.00650]`).

## Next Step for Mounted Promotion Assessment

After Phase 2 `PHASE2_CLEAR_E22B`, the designated dispatch owner may overlay E22-B onto `origin/main` (`307d058c`), apply `dispatch/route_e22b.patch` solely on the dispatch build commit, revert `process.py` back to `a03e78d`, and score with `python -m physiotrust.score_e22b`.
