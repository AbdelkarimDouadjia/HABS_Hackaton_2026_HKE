# PHYSIO-DYNAMICS decision dossier (2026-12-06)

**Decision: NO-GO. M18 stays the incumbent. Nothing is promoted and the submission is unchanged.**

- The frozen pre-onset arm (A2) is **dev_gain_excluded**: −5.26% [−6.55, −4.16] against M18@5.
- A post-hoc, slope-only diagnostic (Amendment 2, descriptive, unconfirmed) estimates a small pre-onset signal:
  **+0.20% [+0.09, +0.31]**. It sits mostly in frontal theta relative power and respiration amplitude. It is
  measured on already-used data, with no shuffle control in the diagnostic and no per-coordinate intervals.
- The 5–10% target was not reached and was not forced.

All numbers are exploratory development evidence. They come from local day-1 sessions that earlier studies already
used. Nothing here is mounted, organizer-scored or independently confirmed.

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
2. **(A) One-slot fallback: rejected.** On 100 day-1 participants, M18@1 beats POP by 3.3% [2.1, 4.5]. The OMEGA
   cohort-2 day-2 observation (M18@1 worse than POP) does not replicate, so no fallback rule is added.
3. **(B) Headroom.** As in (8): the session-level headroom sits in level coordinates, and change coordinates are
   close to their floor.
4. **(C) Covariance at larger n.** With 75 training sessions per fold, shrinkage no longer collapses (λ_b 0.57–0.87,
   compared with 1.0 at 16 sessions). Sample size therefore explains the earlier collapse. But the full-covariance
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
  `evidence_modes()`.
- It gives the Studio one measured, labelled entry for each of these modes:
  - **population**;
  - **personal calibration**;
  - **missing measurement**: per-modality prior fallback, with no cross-modal fill-in;
  - **sequential pre-onset**: "unsupported: not promoted".
- Forecasts stay JSON-identical to the engine's.
- 10 tests OK, including one that checks that an unsupported mode is never marked as supported.
- No separate application was built. The Studio itself was not modified.
