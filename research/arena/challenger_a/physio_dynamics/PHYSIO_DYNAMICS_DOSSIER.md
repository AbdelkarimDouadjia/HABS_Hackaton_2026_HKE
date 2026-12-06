# PHYSIO-DYNAMICS decision dossier (2026-12-06)

**Decision: NO-GO. M18 stays the incumbent. Nothing is promoted and the submission is unchanged.**

- The frozen pre-onset arm (A2) is **dev_gain_excluded**: −5.26% [−6.55, −4.16] against M18@5.
- A post-hoc, slope-only diagnostic (Amendment 2, descriptive, unconfirmed) estimates a small pre-onset signal:
  **+0.20% [+0.09, +0.31]**. It sits mostly in frontal theta relative power and respiration amplitude. It is
  measured on already-used data, with no shuffle control in the diagnostic and no per-coordinate intervals.
- The 5–10% target was not reached and was not forced.

All numbers are exploratory development evidence. They come from local day-1 sessions that earlier studies already
used. Nothing here is mounted, organizer-scored or independently confirmed.

**Interpretation corrections (2026-12-06, after the post-run audit and owner review).**
- "POP" in `run_dynamics.py` is the engine's budget-0 forecast: the fitted **rest-aware prior** (population baseline
  plus the M13 rest prior). It is not a pure population reference. Every "POP" comparison below is against that
  zero-support prior.
- Day 1 and Day 2 involve different sessions and populations (here: day-1 cohorts 2 and 4; OMEGA: day-2 cohort 2).
  Day-1 results are therefore not an exact replication or non-replication of Day-2 observations.
- The change in covariance estimability (section 12, item C) is not attributed to sample size alone: day and
  population also differ.
- The slope diagnostic had no shuffle control, so no trial-specific pre-onset signal is confirmed.
- The frozen NO-GO is retained.

## 1. Revision

| Item | Value |
|---|---|
| Branch | `research/arena-claude-20261205` (worktree `F:/HABS_Competition_Sprint_2026/arena-claude`). Stable `main` `da196ccc` is untouched |
| Start | `6b4fbc54` (OMEGA dossier) |
| Freeze (before any outcome) | `705a694`, `FREEZE_PHYSIO_DYNAMICS.md` sha256 `7dc41643…` |
| Amendment 1 (pre-run audit, before any outcome) | `2469f91`, `AMENDMENT_1.md` `a2dc9b42…` |
| Results + Amendment 2 (frozen before the diagnostic ran) | `d317144`, `AMENDMENT_2.md` `405f3073…` |
| Code | `run_dynamics.py` `8b3963a4…`, `extract_day1.py` `cbd16f85…`, `slope_diag.py` `6b266745…` |
| Outputs | `DYNAMICS_RESULTS.json` `de0b2191…`, `SLOPE_DIAG.json` `e8ba66ea…`, `TIMING_AUDIT.json` `3d7eb6fa…` |
| Private feature cache (outside Git, participant-level) | sha256 `483eafda…`, pinned in the runner |

## 2. Frozen protocol

[`FREEZE_PHYSIO_DYNAMICS.md`](FREEZE_PHYSIO_DYNAMICS.md) and [`AMENDMENT_1.md`](AMENDMENT_1.md).

- **Pre-onset window:** [onset − 6 s, onset), chosen from the outcome-blind timing audit. EDA reads 2 s earlier.
- **Guard:** the window must lie within the recording and after the previous video ends, with no annotation and no
  metadata event inside it.
- **Arms:**
  - Fixed-support: exact M18@5, and A1 (M18 + chronology).
  - Sequential: A2 (M18 + chronology + 11 session-centred pre-onset deviations, ridge, α chosen by inner CV), and the
    gated nonlinear A3.
  - Controls: N1 (shuffled within session) and N2 (lag-1 window).
- **Decision:** A2 against M18@5, margin 1%. Attribution through N1 and N2. One run (`RUN_STARTED.json`: 14:07 UTC).

**Novelty.** The repository's earlier "pre-stimulus" studies forecast *ratings* from organizer questionnaire context.
Pre-onset *physiology* as a predictor of the next clip's physiology is new here. Team 12 uses a [−3, 0) s
pre-stimulus reference for within-clip decoding (`mathiaschebbah/habs`, `tools/hillclimb_cpu_r1.py`); we credit that
idea and apply it to a pre-video forecast.

## 3. Executed commands

All commands are run from `research/arena/challenger_a/physio_dynamics` with the clean-env Python.

```
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B timing_audit.py              # 43 s, annotations/metadata only
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B extract_day1.py --workers 7  # 656 s, exit 0
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B smoke_synthetic.py           # synthetic code-path check only
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B run_dynamics.py              # single run, 176 s, exit 0
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B slope_diag.py                # Amendment 2, 186 s, exit 0
```

```
cd ../omega_predict
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B -m unittest test_predictor test_joint_eb   # 10 OK
```

## 4. Real-data population

- **Selection:** the pinned non-C1 policy (`cohort_filter.mounted_exclusions`). C1, masked and ambiguous codes are
  excluded and cohort 1 is refused.
- **Recordings:** 100 local day-1 recordings (cohort 2: 68, cohort 4: 32), 100 participants, 4,941 aligned trials.
  - 0 eye-access violations in either pass.
  - Organizer-masked targets were not used.
- **Pre-onset availability (all 4,941 trials, recorded in `AMENDMENT_1.md`):** EEG 95%, ECG 90.5%, respiration
  97.3%, EDA 80.3%. Held-fold availability differs slightly (`DYNAMICS_RESULTS.json`, `folds`).
  - `pre_eda_late_change` is never computable in 6 s, so it was dropped before the run (Amendment 1).
  - 133 of 4,941 windows were refused by the guard.
- **Day shift (disclosed):** day-1 sessions are relabelled as the operational day, because M18 fits its rules on
  day-2 sessions.
- **No rest prior for cohort 2:** the 68 cohort-2 sessions have no paired rest recording, so M18's rest prior falls
  back to the population for them. All arms are affected equally.

## 5. Query-key parity

- Every arm is scored on the same 3,991 queries: 100 entries, 4 participant-disjoint outer folds, 25 held sessions
  each.
- Query-key SHA-256: `3e9bef3f…`.
- The M18@5 forecast is asserted equal to the engine's own `apply_eb` for every session.

## 6. Matched primary metrics (equal-modality normalised MAE, held outer folds)

| Arm | Kind | MAE | Gain vs M18@5 | 95% CI |
|---|---|---|---|---|
| **M18@5 (incumbent)** | fixed | **1.1094** | — | — |
| A1 chronology | fixed | 1.1697 | −5.44% | [−6.69, −4.33] |
| **A2 pre-onset (primary)** | sequential | 1.1677 | **−5.26%** | [−6.55, −4.16] |
| A3 nonlinear | sequential | gate closed in all 4 folds (A2 inner-CV gain −5.3% to −5.9% < +2%), so A3 = A2 | | |
| N1 shuffled | control | 1.1694 | −5.41% | [−6.66, −4.33] |
| N2 lag-1 | control | 1.1686 | −5.34% | [−6.59, −4.24] |
| A2 vs A1 (pre-onset contribution) | | | +0.17% | [−0.12, +0.45] |

- **Why A1 and A2 lose.** With mean-zero features and α near the top of the grid, the ridge mainly adds its
  **intercept**: the mean of skewed residuals. Under absolute error that hurts, most of all for EDA (2.05 → 2.28).
- Training-side inner CV showed this before the held folds were scored: A1 −5.9% to −6.2%, A2 −5.3% to −5.9% in
  every fold.

**Amendment 2 (post-hoc, descriptive): slopes only, intercept removed, same folds and α selection**

| Arm | Gain vs M18@5 | 95% CI |
|---|---|---|
| D1 chronology slopes | 0.00% | [−0.03, +0.03] |
| **D2 chronology + pre-onset slopes** | **+0.20%** | [+0.09, +0.31] |
| D2 with lag-1 window | +0.04% | [−0.05, +0.13] |
| D2 vs D1 | +0.20% | [+0.10, +0.30] |
| D2 vs lag-1 | +0.16% | [+0.09, +0.23] |

- α reached the grid maximum (10⁴) in every fold, so the estimator is heavily shrunk.
- α was re-selected with the slope-only model, using the same procedure. This moved the frozen A2's fold-1 choice from
  10³ to 10⁴; in the frozen run, A1 chose 10⁴ in all folds.
- This was not tuned further: that would be optimising on a seen evaluation.

## 7. Uncertainty intervals

Participant-cluster bootstrap, 2,000 draws, seed 20261206, 100 participants. The intervals are given in the tables.

## 8. Per-modality and per-coordinate results

**Per modality (MAE)**

| Arm | EEG | ECG | EDA | Respiration |
|---|---|---|---|---|
| M18@5 | 0.6458 | 1.0274 | 2.0498 | 0.8506 |
| A2 (frozen) | 0.6423 | 1.0578 | 2.2846 | 0.8468 |
| D2 (slopes only, post hoc) | 0.6412 | 1.0281 | 2.0506 | 0.8451 |

**Per coordinate (auxiliary B, headroom).** ORACLE_CONST is a per-session constant with oracle access; it is not
deployable.

| Coordinate | M18@5 | ORACLE_CONST | Oracle headroom | D2 |
|---|---|---|---|---|
| EEG clean_0_1_relative (frontal theta, 4–8 Hz) | 0.653 | 0.524 | 20% | 0.642 (+1.6%) |
| EEG clean_2_2_relative (posterior alpha) | 0.635 | 0.546 | 14% | 0.631 (+0.6%) |
| EEG clean_1_3_relative | 0.459 | 0.382 | 17% | 0.456 |
| EEG clean_2_2_change | 0.836 | 0.814 | 3% | 0.836 |
| ECG heart_rate_change | 1.149 | 1.083 | 6% | 1.149 |
| ECG rr_mad | 0.906 | 0.788 | 13% | 0.907 |
| EDA eda_rise | 1.927 | 1.833 | 5% | 1.927 |
| EDA eda_late_change | 2.173 | 2.073 | 5% | 2.174 |
| Resp resp_log_amplitude | 0.438 | 0.362 | 17% | 0.428 (+2.1%) |
| Resp resp_late_amp_ratio | 1.263 | 1.232 | 3% | 1.262 |

The level coordinates (EEG relative power, rr_mad, respiration amplitude) keep the most session-level headroom, and
they are also where pre-onset state helps. Change coordinates have almost no headroom of either kind. Overall, the
oracle constant is 7.21% [6.32, 8.21] better than M18@5.

## 9. Negative controls

- **Frozen run:** N1 (−5.41%) and N2 (−5.34%) are within 0.16 points of A2, so `shuffle_explains` and `drift_explains` are
  both true. The frozen arm's movement is not trial-specific: the intercept dominates.
- **Diagnostic:** the lag-1 window gives +0.04% [−0.05, +0.13] against +0.20% for the aligned window. This is
  consistent with a small signal tied to the current pre-onset state rather than slow drift. It is post hoc and has
  no shuffle control, so it is not established.
- Lag-1 windows were missing for about 5–6% of held queries.

## 10. Device utilisation and runtime

- **CPU only:** 8 logical cores, Python 3.12.1, numpy 2.4.6, pandas 3.0.1, scikit-learn 1.9.1.
- **Runtimes:**
  - Extraction: 7 worker processes, 656 s wall (43 s median per recording).
  - Evaluation: 4 processes with one BLAS thread each, 176 s. Each outer fold takes about 155 s, mostly Population fits.
  - Diagnostic: 186 s (`SLOPE_DIAG.json`).
- **GPU:** not profiled and not used. Ridge and EB on about 4,000 rows are CPU-bound by I/O and Python, so a GPU would
  not help. No cloud job, no dispatch, and the exposed credential was not used.

## 11. Independent acceptance

- **Pre-run audit** (`habs-evidence-auditor`, read-only, before any outcome): no leakage. It found 2 MAJOR and
  7 MINOR points, all resolved or disclosed in Amendment 1 before the run.
  - MAJOR: an always-empty EDA feature, and a risk that the feature join silently fails.
- **Post-run audit** (`habs-evidence-auditor`, read-only): every table value, CI and label matches the JSON, and the
  decision label follows the frozen rule. It found 2 MAJOR wording issues and 6 MINOR ones, all corrected; see
  [`ACCEPTANCE_POSTRUN.md`](ACCEPTANCE_POSTRUN.md).
  - MAJOR: "alpha" should be theta, and "real" overstated a post-hoc result.

## 12. Scientific decision

1. **PHYSIO-DYNAMICS: NO-GO.** The frozen candidate is excluded. A post-hoc, unconfirmed diagnostic puts any
   pre-onset contribution at about 0.2% overall: about 1.6% on frontal theta and 2.1% on respiration amplitude, and
   none on ECG or EDA. That is one to two orders of magnitude short of the 5–10% target.
2. **(A) One-slot fallback: not supported here.** On 100 day-1 participants, the zero-support rest-aware prior has 3.3%
   [2.1, 4.5] higher error than M18@1. OMEGA's day-2 cohort-2 observation (M18@1 slightly worse than that prior)
   came from a different day and population, so the two are not a replication test of each other. No fallback rule
   is added.
3. **(B) Headroom.** As in (8): the session-level headroom sits in level coordinates, and change coordinates are
   close to their floor.
4. **(C) Covariance at larger n.** With 75 training sessions per fold, shrinkage no longer collapses (λ_b 0.57–0.87,
   compared with 1.0 at 16 sessions). Size, day and population all differ between the two analyses, so the change is
   not attributed to sample size alone. The full-covariance
   J1@5 is 1.16% [0.41, 2.08] *worse* than M18@5, and the diagonal J0@5 is 0.84% [0.12, 1.64] worse. An estimable
   cross-modal covariance still does not beat M18's per-coordinate rules.
5. **(D) E31C.** Independent V4 acceptance is GO_WITH_FIXES. Its three MINOR gaps are defence-in-depth only, and V4
   states none is needed to score a genuine receipt. A `/5` would change the scorer bytes and need a new acceptance,
   so none was made. The scorer is ready at `/4` for the owner's decision. It cannot run until the credential is
   resolved.
6. **(E) E32A: not attempted.** There was no time to build its runner, scorer and independent acceptance without
   displacing the primary work.

## 13. Product integration status

- `omega_predict/predictor.py` (`M18Predictor`, `ForecastPredictor`, now `@runtime_checkable`) gains
  `evidence_modes()`. After the owner review it delegates to `physiotrust/modes.py`, the single source of truth
  that the Studio serves (see section 15).
- It gives the Studio one measured, labelled entry for each of these modes:
  - **rest-aware prior (budget 0)**, not a pure population reference;
  - **personal calibration**;
  - **missing measurement**: per-modality prior fallback, with no cross-modal fill-in;
  - **sequential pre-onset**: "unsupported: not promoted".
- Forecasts stay JSON-identical to the engine's.
- 10 tests OK, including one that checks that an unsupported mode is never marked as supported.
- No separate application was built. The Studio integration is in section 15.

## 14. Median-regression diagnostic and reference integrity (owner request, 2026-12-06)

**Question.** Did PHYSIO-DYNAMICS fail because of the estimator (ridge mean regression with an intercept, scored by
absolute error) rather than because the pre-onset information is weak? Frozen in `FREEZE_MEDIAN_DIAG.md` (sha256
`c953096c…`) with code `median_diag.py` (`9d7b3b3c…`), committed in `05e6980` before it ran. One run, exit 0,
1,554 s on CPU (4 parallel outer folds). Output `MEDIAN_DIAG.json` sha256 `cf210c17…`.

**Data role.** Training side only: inner validation inside each of the 4 outer training sets, 300 entries from 100
participants (each participant is inner validation in 3 outer training sets; the bootstrap pools them by participant).
Fully isolated inner fitting: validation fold i is residualised by `Population(T − i)` and meta-training fold j by
`Population(T − i − j)`, so no inner-validation participant influences baselines, rest priors, EB rules or residual
transformations used for fitting. The Day-1 cache was already exposed; everything here is exploratory.

| Arm (vs Z0 = exact M18@5) | Relative change in error (positive = lower) | 95% CI |
|---|---|---|
| S1 participant-weighted median intercept (static) | +0.04% | [−0.10, +0.18] |
| C0 conditional median on chronology (static) | +0.03% | [−0.10, +0.17] |
| C1 C0 + 11 pre-onset deviations (candidate 1) | +0.41% | [+0.18, +0.66] |
| C1s C1 with pre-onset rows shuffled within session (control) | +0.03% | [−0.11, +0.18] |
| SEL per-coordinate choice among Z0, S1, C1 (candidate 2; no-update can win) | +0.32% | [+0.10, +0.55] |

- **Decision (frozen rule): `closed`.** C1 is below +1.0%, and C1 − C0 = C1 − C1s = 0.38 points, below 0.5. The
  pre-onset direction is closed for today's submission.
- **Reading.** Static robust corrections (S1, C0) are about zero, so the earlier ridge failure came from the
  estimator's intercept, not from missing static correction. With a median estimator the pre-onset information is
  small but beats its shuffle control by 0.38 points (point estimate; no interval was predeclared for that
  difference). It sits mostly in respiration amplitude (per-coordinate MAE 0.442 → 0.418; SEL picks C1 in 16 of 16
  inner fits) and frontal theta. This inner-validation result is not on the same data role as the frozen outer A2
  result (−5.26%), so the two are not a matched comparison.
- **Missing-feature fallback:** exact (maximum absolute pre-onset contribution on rows with all features missing
  = 0.0).

**Reference integrity (same records, matched queries).**
- QGATE (support modality treated as missing when quality is in (0, 0.8)) altered 6 of 5,211 support entries
  (0.12%): label `insufficient_natural_integrity_variation`. QGATE −0.05% [−0.13, 0.00]; matched random removal
  QRAND −0.00%; QGATE vs QRAND −0.04% [−0.12, 0.00].
- The strong simple robust reference TRIM1 (drop the support value farthest from the median) had 0.67%
  [0.34, 1.00] higher error than M18 on these mostly clean sessions, the same clean-data cost seen in E30C.
- `integrity_feasibility.py` → `INTEGRITY_FEASIBILITY.json` (`5af4c451…`, LF; metadata and annotations only): all 607
  annotated "artefact" markers in the 100 local Day-1 recordings are point events outside the video clips (200 before
  the first clip, 407 between clips). None falls in any of the 949 calibration windows (orders 1–10). Time base
  checked: 4,941 of 5,204 `emotion_video` onsets fall inside placed windows, which equals the aligned trial count.
  (The audit's first run used a positive-length overlap test, which can never fire for point markers; it was
  replaced by a closed-interval test and rerun. The count of 0 in calibration windows is unchanged.)
- An independent read-only audit (`habs-evidence-auditor`) of the Studio text and these claims returned
  GO_WITH_FIXES. Its fixes were applied: an unreceipted quality figure was replaced by the receipted MEDIAN_DIAG
  count; the OMEGA cross-modal zero is described as a construction, not a test; rounding (A2 upper bound 6.5); the
  one-slot denominator; and the fallback scope (point forecast only; rest prior only with a resting recording).
- **Conclusion.** Natural evidence is insufficient for an artifact-informed calibration experiment on these
  recordings: calibration clips are almost never quality-degraded, and the annotated artefact tasks happen between
  clips. E29C and E30C used synthetic perturbations; they show mechanism, not natural prevalence. No integrity-aware
  policy is promoted. Team 19's per-person EEG thresholds remain their work, and nothing from them was reused.

## 15. Studio integration (owner request, 2026-12-06)

- `physiotrust/modes.py` is the single source of truth for `evidence_modes()`. `M18Predictor.evidence_modes()`
  returns it.
- Modes: rest-aware prior (budget 0), personal calibration (1/3/5/10), missing measurement (fallback only), and
  sequential pre-onset (refused, `MODE_NOT_SUPPORTED`, with its evidence). Limits: calibration integrity, and
  aggregate-only historical assurance (E16), never transferred to an individual session.
- `physiotrust/server.py`: `GET /api/modes` (modes, limits, end-to-end demonstration) and `POST /api/mode`.
  `physiotrust/studio/index.html` gains a "Forecast modes" page in the existing Studio.
- The demonstration uses real engine calls on one synthetic session. Its numbers illustrate mechanics, not accuracy.
  With EDA removed from calibration, EDA forecasts equal the budget-0 forecast exactly (difference 0).
- Tests: `physiotrust/tests/test_modes.py` (5 OK, including the HTTP 422 paths and all four missing modalities) and `omega_predict/test_predictor.py` (4 OK). Checked in the
  browser: page renders; refusal, missing-EDA and budget runs work end to end.

## 16. Decision-value study and the Nexus product (6 Dec)
- **Decision-value study** (`../nexus_decision/`, frozen and committed before running, 4e6a1e6). For each held
  query and coordinate, the decision is whether this session lies above or below the population expectation; a
  policy either supports the sign of M18's forecast or sends the coordinate to review. Multipliers were chosen on
  CAL only. Attempt 1 failed (MemoryError, no outcome); attempt 2 ran the identical frozen code with 2 workers
  (`RUN_FAILED_NO_RESULT.md`, addendum). 100 participants, exposed development, participant bootstrap.
  - Point-only policy (acts wherever the forecast is nonzero): 84.8% of eligible coordinates acted on, **31.5% wrong
    direction**.
  - Matched risk (target 10%): reference EQ_COORD acts on 20.1% (risk 12.0%); E19 shape 21.6% (10.9%); NEXUS
    22.7% (11.6%). NEXUS review burden is 2.6 points lower than the reference [0.6, 4.6], far from the frozen
    20% relative reduction, and NEXUS acts on 2.3 points **less** than its shuffled-scale control [0.7, 3.9]
    (the shuffled control has higher risk, 12.9%). **Decision: `no_decision_gain`.**
  - Matched action (30%, secondary): NEXUS 18.7% error vs GLOBAL 16.5% (+2.2 points [0.7, 3.7]); equal-modality
    13.8%, equal-coordinate 14.4%, E19 shape 14.8% [E19 vs GLOBAL −1.7 points, 0.7–2.8]. NEXUS intervals were 33%
    narrower at matched risk (mean half-width 0.837 vs 1.252), yet no better for decisions. Targets were matched on
    CAL, so HELD rates differ from 10% and 30%. Exploratory only; not a selection.
  - Reading: calibrated intervals cut wrong supported decisions from about 31% to 10–13%, but only by sending
    about 77–87% of coordinates to review. Personal scales did not beat simple references by the frozen margin.
    No real review or acquisition savings are claimed.
  - Independent read-only audit: CONFIRMED `no_decision_gain` (burden and shuffled-control conditions fail).
    Code-vs-freeze deviations it found, neither able to change the verdict: the shuffle seed is 20261206 + fold
    (the freeze names 20261206), and the reference is chosen on the mean of per-fold CAL action rates.
  - A second independent read-only audit (another session) confirmed every number and the label, and asked that
    these limits be stated: (a) pooling the reference choice across folds is not specified in the freeze; the bias is
    of unknown direction (participants hold different roles across folds), though the HELD ranking agrees; the matched-action reference (GLOBAL) has no frozen rule
    and was a near-tie on CAL. (b) Denominators are matched across policies (finite y and p only); excluded entries
    are neither review nor error, and their count was not recorded. (c) The shuffled control is one permutation; at
    matched risk it acts 2.3 points more at 1.3 points higher error, so neither policy dominates.
- **PhysioTrust Nexus** (`/nexus`, Studio at `/` kept as fallback): same endpoints (/api/health, /api/evidence,
  /api/modes, /api/mode, /api/decide), synthetic engine only. Browser QA: `../nexus_product/NEXUS_BROWSER_QA.md`
  (10 lab scenarios identical to direct API replies; malformed, gateway, failure and timeout paths; 375 px layout;
  keyboard focus). An independent read-only audit of the page's claims led to added exposure, date, CPU,
  population and denominator caveats.
