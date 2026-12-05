# Scientific Decision — E22 (Neon / CHALLENGER_B)

## Current Decision Status

- **Mounted HABS Decision (`mounted_e22_status`):** **`NOT_RUN_PENDING_AUTHORIZED_DISPATCH`**
- **Local Synthetic BDF End-to-End Decision (`score_e22 --allow-fixture`):** **`PROVISIONALLY_STRONG_LOCAL_ONLY`**
- **Selected Arm (under frozen fallback rules):** **`C1_LAGRANGIAN_TAIL_BOX`**

> [!IMPORTANT]
> Local synthetic BDF fixtures verify software mechanics, FIT-only isolation, causal prefix invariance, Holm-Bonferroni gating, `SHA256SUMS.txt` verification, and `score_e22` decision logic. They carry **zero empirical HABS weight** and cannot trigger `PROMOTE_TO_CHAMPION`, which requires `mode == "organizer_mount"` with externally verified `trusted_provenance` on the authorized HABS runner.

## Evidence Summary (`RESULTS.json`)

### 1. Local Multi-Participant Day-1 + Day-2 Synthetic BDF Run (`seed=42`, `60` Day-2 + `6` Day-1 recordings)
- **Extraction & Parity:** `job_status = "completed"`, `elapsed_seconds = 185.968`, `eye_access_violations = 0`, `sessions_by_day = {"1": 6, "2": 60}`, `sessions = 60`, `queries = 300`, `stage_a_query_key_parity = True`, `SHA256SUMS.txt` verified (`0` problems).
- **`E19_INCUMBENT`:** `session_fraction_ge80_rate = 0.9333` (`ci95 = [0.8667, 0.9833]`), `wid = 150,237.96`, `isc = 150,238.13`, `worst_modality_cov = 0.9600`, `finite_availability = 1.0`, `min_m_eff = 15`.
- **`C1_LAGRANGIAN_TAIL_BOX` (ADVANCES locally):** `session_fraction_ge80_rate = 0.9333` (`ci95 = [0.8667, 0.9833]`), `wid = 113,128.04` (`width_ratio = 0.7530`, `-24.7%`), `isc = 113,128.21` (`isc_ratio = 0.7530`), `p_holm = 0.0040 < 0.05` (`holm_rejected = True`), `worst_modality_cov = 0.9600`, `passed_all = True`.
- **`C2_ADAPTIVE_TAIL_ASSURED` (FALLS BACK locally):** `mean_usable_support = 4.55` (`< 5.0`), `wid = 99,405.42` (`width_ratio = 0.6617`, `p_holm = 0.0040`), `worst_modality_cov = 0.9650`, `session_fraction_ge80_rate = 0.9000`, **but `ci95 = [0.8167, 0.9667]` (`CI LB < 0.85` at `N=60`)**. Per `FREEZE_E22.md` §5, `C2` fails the `>= 0.85` validity lower bound and falls back cleanly to `C1_LAGRANGIAN_TAIL_BOX`.
- **Negative Controls:** All 3 passed (`NC_INVERTED_TAIL_WEIGHTS` `width_ratio = 2.4999`; `NC_CAUSAL_PERTURBATION` `max_abs_diff = 0.0`; `NC_SMALL_M8_ABSTENTION` `is_infinite = True`).

### 2. Standalone Heterogeneous Heavy-Tailed Benchmark (`seed=20261205`)
- Mirrors E19 mounted modality asymmetry: `E19_INCUMBENT` achieves `eeg_cov = 1.0000`, `eda_cov = 0.9343`, `wid = 19.1388`, `isc = 20.0295`.
- `C1_LAGRANGIAN_TAIL_BOX` reduces width to `5.0164` (`ratio = 0.2621`) and ISC to `5.7178` (`ratio = 0.2855`) while lifting `eda_cov` (`worst_modality_cov`) from `0.9343` to `0.9481`.
- `C2_ADAPTIVE_TAIL_ASSURED` reduces width to `4.5147` (`ratio = 0.2359`) and ISC to `5.1460` (`ratio = 0.2569`).
- `NC_INVERTED_TAIL_WEIGHTS` degrades width to `141.0424` (`ratio = 7.3694`) and ISC to `141.9310` (`ratio = 7.0861`).

### 3. Prior Mounted Baseline Reference (Authorized Runs, Preserved Untouched)
- **E19 (`47458157945`, `cpu`, `786.807s`):** `session_fraction_accepted` (`109` sessions, `4,195` queries, `85c7cded...`), `session_fraction_ge80_rate = 0.9083 [0.8532, 0.9541]`, `width_ratio_vs_stage_a_cf = 2.3187`, `worst_modality_cov = 0.9409`.
- **E20 (`47460183328`, `cuda`, `1299.682s`):** `practical_gain_excluded` (`203` PIDs, `252` videos, `T3 - T2 = +0.00015 [-0.00469, +0.00650]`).

## Next Step for Mounted Promotion Assessment

Only upon explicit coordinator/owner authorization: temporarily apply `dispatch/route_e22.patch` on the dispatch build commit, immediately revert `process.py` back to `a03e78d`, retrieve artifacts + external `PROVENANCE_E22.json`, and run `python -m physiotrust.score_e22` to adjudicate `PROMOTE_TO_CHAMPION` vs `NEGATIVE_RESULT` vs `NO_GO_TECHNICAL` on real HABS Day-2 data.
