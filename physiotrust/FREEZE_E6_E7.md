# Frozen protocol: Full-Dataset Coverage & Day-1 Generalization (E6) and Modality Reliability Mechanism (E7)

Frozen on 2026-11-26 before any HABS cloud execution of E6 or E7. This protocol is never edited retroactively after observing outcomes; any pre-dispatch amendment is recorded as a dated addendum below.

## 0. Exposure Disclosure and Scientific Boundaries

- **Exposed non-C1 populations.** This campaign is the **ninth** exposed look at the authorized non-C1 HABS cohorts (cohorts 2, 3, 4, 5). None of these results constitutes an independent untouched holdout. All results are reported as *exposed full-dataset development evidence*.
- **Motivation from verified E3–E5 coverage.** The completed eye-free H100 run (`45691026926`, job `20261125T200319-2db263`, commit `787e845`) extracted **322 recordings / 203 participants / 14,600 rows** across all four non-C1 cohorts in 259 s (`PHYSIOTRUST_EYEFREE_COVERAGE.json`), including 188 Day-1 sessions, 109 Day-2 sessions, and 25 Day-3 sessions. Because the established E3–E5 protocol evaluated Day-2 sessions exclusively, 213 of 322 extracted sessions (66.1%) — including **100% of Cohort 4 (49 recordings) and 100% of Cohort 5 (14 recordings)** — were excluded from evaluation.
- **Strict day separation.** Day-1 and Day-2 sessions are scientifically distinct protocols and are **never pooled** into one favorable aggregate. Day-1 models train strictly on Day-1 rows (zero Day-2/Day-3 rows enter Day-1 population fitting, rest calibration, or conformal calibration). Day-2 evaluation preserves the established Day-2 protocol.
- **Zero eye-tracking rule.** Extraction uses the guarded four-modality raw pathway (`physiotrust/raw/`, EEG/ECG/EDA/Respiration only). Total `eye_access_violations` must equal integer `0`.
- **Protected data exclusion.** Cohort 1 candidate codes and organizer-masked rows remain excluded via `cohort_filter.mounted_exclusions`. Outputs are aggregate JSON only; any participant-code pattern is refused before write.

## 1. Stage A — Complete Cohort × Day Coverage Audit

For every authorized non-C1 recording day (Days 1, 2, 3) and cohort (Cohorts 2, 3, 4, 5), report aggregate counts separating:
1. Extracted recordings and unique recorded IDs.
2. Sessions passing chronological and single-cohort validity checks.
3. Sessions with ≥ 1 valid later first-exposure query clip (`order > 10`, after early window, non-overlapping video).
4. Per-modality finite target share and resting-state feature share.
5. Exclusion counts by exact reason (`invalid_chronology_or_cohort`, `no_late_matched_queries`).

## 2. Campaign E6 — Day-1 Within-Session Reliability & 4-Cohort LOCO

**Question:** Does the eye-free M18 physiological personalization and pre-query reliability method provide calibrated intervals, personal interval-score gains, selective ranking, and cross-cohort transfer on **Day-1 sessions**, including previously unscorable Cohorts 4 and 5?

**Protocol (strictly Day-1 only):**
- **Eligible rows:** `frame[frame.day == 1]`, available-coordinate four-modality design.
- **Model:** Exact eye-free M18 point predictor + 3-fold inner participant-cluster conformal calibration, trained strictly on Day-1 training folds (`sessions_fn` restricted to `day == 1`).
- **Matched budgets:** Nominal support budgets `k ∈ {0, 1, 3, 5, 10}` scored on identical budget-matched query keys from the same outer-fold fitted models (4 participant-disjoint outer folds, seed pinned to frozen protocol).
- **E6a (Day-1 held-ID budget curve and primary one-slot contrast):**
  - Frozen rules `C_calibrated`, `P_personal`, `F_flag` evaluated at every budget `0/1/3/5/10`.
  - Primary Day-1 one-slot contrast with frozen equivalence margin `δ = 0.01` normalized MAE (90% ID-bootstrap CI) and 90% personal-vs-global interval-score gain (95% ID-bootstrap CI).
- **E6b (Day-1 4-cohort Leave-One-Cohort-Out):**
  - Every Day-1 cohort held out in turn (population model, normalization, penalty selection, rest priors, and conformal multipliers fitted strictly on the remaining Day-1 cohorts).
  - Minimum evaluable held-cohort size: `MIN_HELD_COHORT_IDS = 8` at every scored budget (`0`, `1`, `5`, `10`). Smaller cohorts are reported as `insufficient_held_ids` and never pooled.
  - Frozen decision rules (identical to E5):
    - `calibration_transfers`: in every scored cohort, 80% and 90% personal and global budget-5 coverage ≥ nominal − 0.05.
    - `personalization_transfers`: in every scored cohort, budget-5 90% global-minus-personal interval-score gain > 0 with 95% ID-bootstrap CI lower bound > 0.
- **E6c (Day-1 held-theme double-unseen check at budget 5):**
  - Descriptive report of budget-5 intervals and selective ranking when both participant and stimulus theme are held out on Day-1.

## 3. Campaign E7 — Modality-Specific Reliability Mechanism (Clean Full Population)

**Question:** Why do physiological modalities differ sharply in minimal-calibration reliability gains (exploratory local C2 F2 clue: ECG +20.1% interval-score gain, Respiration ρ = 0.63 error ranking, EDA 0% / undefined)?

**Protocol (evaluated separately on clean Day-2 and clean Day-1 outer-fold records; never pooled):**
- **Modalities:** `EEG`, `ECG`, `EDA`, `Respiration` (4 endpoints).
- **Budgets:** `k ∈ {1, 5}` (minimal calibration vs standard budget).
- **Per-modality metrics (ID-cluster bootstrap, 4,000 draws, fixed seed):**
  1. `usable_support_rate`: fraction of sessions with ≥ 1 finite support observation in that modality at budget `k`.
  2. Proper interval-score decomposition at 90%: `interval_score90 = width90 + undercoverage_penalty90`, alongside empirical `coverage90`, for `personal`, `global`, `raw`, and `shuffled` arms.
  3. Contrasts: `global - personal`, `shuffled - personal`, and `raw - personal` 90% interval-score gains with 95% ID-bootstrap CIs.
  4. **Multiplicity control:** Holm-Bonferroni adjusted two-sided bootstrap p-values across the 4 modalities within each `(day, budget)` family (`α = 0.05`).
  5. **Error ranking:** Spearman correlation between modality personal scale and later query MAE, with 95% ID-bootstrap CI and Holm-Bonferroni adjusted p-value across the 4 modalities.
  6. **Heteroscedasticity diagnostic:** IQR / median of per-session modality query MAE.

**Frozen E7 Decision Rules (within each day separately, at budget 1 and budget 5):**
- A modality's personal 90% interval gain is classified as `confirmed_exposed` iff `gain > 0`, 95% CI lower bound > 0, **and** Holm-Bonferroni adjusted p-value < 0.05; `worse_exposed` iff `gain < 0`, 95% CI upper bound < 0, and Holm p < 0.05; `undefined` if fewer than 8 sessions have finite values; otherwise `not_resolved`.
- The same Holm-Bonferroni rule classifies modality error-ranking Spearman association.

## 4. Computational Limits and Mechanical Scoring

- **Wall budget:** 3,300 s hard wall (extraction ≤ 1,500 s; analysis stages ≤ 1,500 s run concurrently; finalization 90 s). CPU-only by design; no GPU use is claimed.
- **Scorer:** `physiotrust/score_e6_e7.py` refuses any receipt with non-zero eye-access violations, incomplete stages, non-finite statistics, malformed nodes, or mismatched protocol/code provenance before applying the frozen E6 and E7 rules.
- **Dispatch policy:** Requires separate explicit owner approval for both repository push and single HABS dispatch. Never dispatches automatically.
