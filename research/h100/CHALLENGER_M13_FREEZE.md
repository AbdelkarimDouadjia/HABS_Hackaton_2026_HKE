# Pre-Registered H100 Challenger M13: Noise-Guarded Operator-Matched Multimodal Pre-Video Rest (Zero Eye) + Unified Out-of-Fold Exact Laplace/Huber/Normal MAP Empirical Bayes

**Status:** Prepared for owner approval (NOT dispatched; previous H100 approvals do not carry over).  
**Base Commit:** `4b9a45323cfdb15a003eafec7ff400d4d589765f` (public `origin/main`, H100 run `45300140173`, job `20261124T004920-30d973`).  
**Current Frontier on Primary H100 Grid (78 held-out IDs / 2,620 queries, pre-video strict Day 2, budget 5):**
- Retained large-scale development champion: **M7 = `1.044535` MAE** (Level 1 champion replacement bar: `<= 1.023644`, `-2.0%`).
- Best measured H100 model: **M10 = `1.028972` MAE** (`-1.49%` vs M7; fixed EEG `0.6971 -> 0.6778`, failed Label B 2% bar).
**Branch:** `research/multimodal-rest-robust-eb` (neutral renaming of local research commit `2d9286c`; behavior identical, see the release-candidate evidence).

---

## 1. Mechanistic Diagnosis of M10 (`1.028972` MAE)

Run `45300140173` (`4b9a453`) established that per-coordinate nested shrinkage on the median baseline (`M11 -> M10`) repaired M7's EEG regression (`0.6971 -> 0.6778`) and lowered primary MAE to `1.028972`. However, inspecting the `45300140173` receipt and local non-C1 mechanistic diagnostics revealed three remaining structural limitations on the exact `M11` baseline:

1. **Median-Residual Skewness-Bias Paradox & Destructive Forced Change Shifts (`Median(X + Y) != Median(X) + Median(Y)`):**
   - In run `45300140173`, M10's hardcoded `1.00`-weight L2-mean `adaptive` shift on changes made changes **strictly worse than zero calibration** on every primary grid: `held_id/strict` (`M11 1.1610 -> M10 1.1712`), `held_id/available` (`M11 1.1175 -> M10 1.1348`), and `all_days_held_id/strict` (`M11 1.2751 -> M10 1.2870`).
   - Meanwhile, M10 worsened EDA (`held_id/strict` `1.6336 -> 1.6359`, `held_clip/strict` `1.9624 -> 1.9911`, `held_id/available` `1.6791 -> 1.6857`) because ANOVA mean-space variance ratios collapse under phasic SCR kurtosis (`13–112`) and L2-mean shifts pull predictions away from skewed conditional medians.
   - **Solution:** Unified out-of-fold MAP Empirical Bayes across all 12 coordinates combining ANOVA L2 penalties, 50%-breakdown `MAD / ln(2)` within-session Laplace scales over robust between-session median variance (`robust_laplace_penalties`), and our exact closed-form $O(n \log n)$ Laplace-Normal MAP theorem:
     $$\theta^* = \arg\min_\theta \sum_{t=1}^n |r_t - \theta| + \frac{\lambda}{2}(\theta - \mu_0)^2 = \operatorname{median}\!\left(\{r_1, \dots, r_n\} \cup \left\{\mu_0 + \frac{n - 2k}{\lambda} : k=0, \dots, n\right\}\right)$$
     selecting per coordinate via strictly out-of-fold inner training MAE among `{zero, normal, huber(1.0), laplace(1x), laplace(2x)}`.
2. **Under-Utilized Pre-Video Resting BDFs (Zero Eye):**
   - 320 of 322 mounted sessions have verified pre-video resting-state BDFs, yet M10 extracts only 1 scalar (`resp_log_amplitude`) with fixed `rest_ridge = 10` and in-sample EB estimation.
   - `session_rest.multimodal()` extracts 6 verified pre-video `[5, 65]`s exact-operator features (`rest_clean_{0_1,2_2,1_3}_relative`, `rest_rr_mad`, `rest_resp_log_amplitude`, `rest_eda_std`) while explicitly dropping gaze/pupil (`by_name.pop("gaze", None)`), enforcing strict stream-ambiguity (`len == 1`), chronology, unit, and fractional-sampling-rate EDA length checks.
   - Each 1D resting prior is fit with median/IQR scaling clipped to `[-4, 4]`, inner 5-fold ID-grouped Huber/L2 ridge CV, cross-fitted out-of-fold, and **matched intercept-only + paired participant-level 1-SE null rejection** (a resting predictor is accepted only if out-of-fold CV MAE beats the best of zero / L2-mean / Huber-0.5 / L1-median intercept-only models by more than 1 participant-level paired standard error) to make it unlikely that pure-noise resting features pass via a constant bias or random sampling fluctuation (the best of 12 slope settings is compared against the best of 5 null models on the same CV errors without a multiplicity correction, so this is a guard, not a guarantee).
3. **Strict Attribution & Fairness Parity:**
   - **M13** and **M14** operate on the **exact same `M11` population residuals (`residual_s`)** and **exact same Day-2 inner calibration scope (`all_days=False`)** as M10, isolating calibration & resting-prior gains with zero population-model confounding and modest runtime overhead (measured only in a local CPU rehearsal, no H100 and no CUDA: 1.05–1.48x per gating stage; model fitting runs on the H100 host CPU).

---

## 2. Pre-Registered Arms (Pre-Video Gating Cells Only; M0–M12 Bit-Identical)

- **M0–M12, full:** Strictly untouched (`max_abs_diff <= 1e-12` asserted against H100 run `45300140173`). Conditional task (`observed_context_and_quality`) stays strictly at its original 8 arms (`M0..M6, full`).
- **M13 (primary challenger):** `M11` nested-penalty median baseline + noise-guarded exact same-operator multimodal level pre-video rest (`EEG 3 relative bands`, `ECG rr_mad`, `Resp resp_log_amplitude`; zero eye, zero cross-operator EDA coupling) + unified out-of-fold exact Laplace/Huber/Normal MAP EB across all 12 coordinates (Day-2 inner calibration scope `all_days=False`).
- **M14 (embedded exploratory probe, `+ rest_eda_std`):** Identical to `M13` plus the exploratory cross-operator resting-EDA prior (`rest_eda_std -> eda_late_change, eda_rise`), isolating resting-EDA transfer (`M13 -> M14`) across all cohorts inside the same H100 run without exposing the primary challenger to GSR resting-gain drift.

---

## 3. Evidence Status & Exposure Disclosure (Stated Before Any H100 Run)

An H100 run of `M13–M14` is a **fourth exposed-development look** at the same non-C1 H100 grid (after runs `45246498763` [M5], `45276069660` [M7], and `45300140173` [M10]). It is **NOT independent confirmation**:
1. The M10 change-calibration weakness (`M11 < M10` on changes) and EDA weakness were inspected in run `45300140173`.
2. Local C2 Day 2, C2 Day 1, and Cohort 3 datasets are previously exposed development cohorts.
3. Resting-state multimodal priors (especially `rest_eda_std`) have **never been tested outside C2 locally** because local Cohort 3 CSVs lack resting BDFs; H100 will be their first multi-cohort test.
4. No protected C1 reserve or organizer-masked targets are accessed. Results remain exposed-development evidence and cannot be presented as confirmatory validation.

---

## 4. Run Validity (Checked First by `score_m13.py`)

The H100 run is **invalid** (no M13/M14 conclusion drawn; no automatic rerun without new owner decision) if ANY of the following fail:
1. Any `M0–M12` or `full` MAE or recorded-ID 95% CI differs from run `45300140173` by `> 1e-12` in any gating cell (at budget 5 OR budget 0), or any crossed `id_clip` CI differs beyond GPU tolerance (`atol=1e-10, rtol=1e-9`).
2. Any gating cell's `query_key_sha256` differs from run `45300140173`.
3. `m13_arms` is False in any fold of any gating cell. (`m13_rest_fitted_coords` is reported per fold as a diagnostic; see amendment A2.)
4. Any `"participant_id"` key or individual `rest_*` feature column leaks into the serialized JSON receipt.
5. Any required metric, CI bound, or stratum is missing, `None`, non-finite, or unscored: M13 and M14 MAE in every gating cell, and the gain, percent, ID CI, LOO range and improved/worsened counts of every gating contrast (plus the crossed ID x clip CI wherever run `45300140173` reported one).
6. The receipt's `code_sha256` map differs in any entry from the sha256 of the `research/h100` code files at the approved commit (`score_m13.py --revision <sha>` computes this from git).

---

## 5. Frozen Decision Rule (Applied Mechanically by `score_m13.py`)

**Label A: "M13 beats M10 — new best measured model (exposed development)".** All of:
1. `pre_video/held_id/strict/b=5/overall`: `M10 -> M13` relative gain **>= 0.5%**.
2. Same cell: `M10 -> M13` recorded-ID 95% LCB **> 0** AND crossed ID×clip 95% LCB **> 0**.
3. Same cell: `M10 -> M13` min LOO **> 0** AND `improved > worsened`.
4. `pre_video/held_clip/strict/b=5/overall` AND `pre_video/held_theme/strict/b=5/overall`: `M10 -> M13` gain **>= 0**.
5. `pre_video/held_id/strict/b=5/no_eye` (`M10 -> M13` ID 95% LCB **> 0**) AND `pre_video/held_id/available/b=5/overall` (`M10 -> M13` gain **> 0**).
6. `pre_video/all_days_held_id/strict/b=5/strata/excluding_design_cohort` (non-C2 C3+C4+C5): `M10 -> M13` gain **> 0** AND recorded-ID 95% LCB **> 0**.
7. **Changes & EEG integrity:** `pre_video/held_id/strict/b=5/changes`: `M13 < M10` AND `M13 <= M11`; AND `pre_video/held_id/strict/b=5/EEG`: `M13 < M7`.

**Label B: "M13 replaces M7 as retained large-scale development champion".**
Passes Label A AND achieves `M7 -> M13` relative gain **>= 2.0%** (MAE `<= 1.023644` on the 78-ID / 2,620-query primary grid) with `M7 -> M13` AND `M3 -> M13` both passing ID & ID×Clip LCB > 0, min LOO > 0, and `improved > worsened`.

**Secondary Biophysical Audits (reported separately, non-gating for Label A/B):**
- `M13 -> M14` on `overall`, `EDA`, and non-C2 `excluding_design_cohort` (isolates exploratory cross-operator `rest_eda_std` transfer).
- `M10 -> M14` and `M7 -> M14` on `overall` and `excluding_design_cohort`.

---

## 6. Amendments before dispatch (written 2026-11-24, before any H100 outcome for M13 or M14)

The H100 M13/M14 outcome does not exist yet. These amendments come from an independent read-only audit of commit
`2d9286c` and a regression check of the scorer against the real run `45300140173` receipt. None of them changes the
M13/M14 estimator: the M0–M14 values on the synthetic fixture are bit-identical before and after.

- **A1. Neutral naming.** Module, test, freeze file, calibrator function, receipt fields and protocol key now carry
  scientific names: `robust_rest_eb.py`, `test_robust_rest_eb.py`, `CHALLENGER_M13_FREEZE.md`, `train_m13_calibrators`,
  `m13_*` / `m14_*` receipt fields and `m13_challenger_contrast`. The method is unchanged. Local research provenance:
  commit `2d9286c` (the full rename map is kept in the team's local review record).
- **A2. Validity rule 3.** If the 1-SE guard honestly rejects every rest prior in a fold, M13 in that fold is the EB
  rule alone. This is a result, not an invalid run. Only `m13_arms` (the code path ran) is a validity condition.
- **A3. Validity rule 5 implemented as written.** Before this amendment the scorer treated missing or `None` M13 values
  as a gate failure but still reported `run_valid = True`. That contradicted rule 5, and the old test locked it in.
  Now any such value makes the run invalid.
- **A4. Parity coverage.** Rule 1 now also checks `all_days_held_id/strict/overall` at budgets 5 and 0. Previously only
  its non-C2 stratum was checked.
- **A5. Code provenance (new rule 6).** The scorer requires `--revision` and checks every `code_sha256` entry of the
  receipt against git. It was validated on run `45300140173`: all 24 code files at `4b9a453` match.
- **A6. Recording safety.** `runner.measure` now isolates `session_rest.multimodal`. Any exception falls back to
  missing rest values (counted as `rest_multimodal_exception_sessions`) instead of dropping the recording. Before this,
  an `AssertionError` (caught by `measure` but not by `multimodal`) would have dropped the recording, changed M0–M12 and
  made the run invalid. A unit test fails on the original runner and passes on the amended one.
- **A7. Wording.** Timings were described as H100 timings, but they come from a local CPU rehearsal (no H100, no CUDA).
  The null guard is called a guard, not a guarantee.

Unchanged: arms, estimator, comparator (M10 for best measured; M7 2% rule for champion), gates 1–7, Label B, exposure
disclosure (fourth look), and the no-rerun policy.
