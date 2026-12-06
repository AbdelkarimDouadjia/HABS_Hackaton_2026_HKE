# OMEGA decision dossier (2026-12-06): can a joint cross-modal model beat M18?

**Decision: NO-GO. Neither prespecified candidate (J1, J1R) beats M18, and no session-level stimulus correction does either. M18 stays the incumbent.** Other model classes were not tested.

Phase A failed both frozen GO rules, so Phase B (held outer folds) was refused by the runner and never ran. Every number
below is a training-only cross-fit on the exposed local cohort 2 (32 participants, 96 outer-fold-by-participant
entries). None of it is a mounted, organizer-scored or held-out result.

## 1. Revisions and commands

| Item | Value |
|---|---|
| Branch | `research/arena-claude-20261205`, worktree `F:/HABS_Competition_Sprint_2026/arena-claude` |
| Starting checkpoint | `864ff511`; stable `main` `da196ccc` (unchanged) |
| Freeze (before any outcome) | `5277973`, `FREEZE_OMEGA_P1.md` sha256 `a18e691a…` |
| Amendment 1 (before any outcome) | `645035b`, `AMENDMENT_1.md` `9aa24f51…` (Phase B labels; integrity check) |
| Amendment 2 (after Phase A, diagnostic only) | `74107dc` + crash fix `a05d48c`, `AMENDMENT_2.md` `a0a72302…` |
| Results commit | `a8758ec` |
| Code at Phase A | `joint_eb.py` `42646a03…`, `run_omega.py` `4f3f83e8…`, engine `e9576262…` |
| Inputs | feature cache sha256 `18166371…` (hash-pinned in `run_omega.load_frame`) |
| Outputs | `OMEGA_P1_RESULTS.json` `dfd3cb64…`, `VIDEO_DIAG.json` `ec5bf9da…` |

```
cd research/arena/challenger_a/omega_predict
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B run_omega.py --phase A     # exit 0
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B video_diag.py              # exit 0
F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B -m unittest test_joint_eb test_predictor   # 6 + 3 OK
```

`run_omega.py --phase B` refuses to run while Phase A is NO-GO. It was not attempted.

## 2. Population and contract

- **Population.** Local cohort 2 only, eye-free features, outer-training participants of a 4-fold participant-disjoint
  split (`sm.folds(frame, 4, "session-outer", seed)`), with 3 inner folds per outer fold. This data has been exposed in
  earlier work, so it cannot confirm anything. The original C1 reserve, masked organizer targets and eye streams
  were not touched.
- **Contract (pre-video).**
  - Allowed: the population baseline (stimulus context, video identity), the session's rest features (M13 prior), and
    support clips with order ≤ k and exposure 1.
  - Forbidden: query targets, query-window quality, later clips, test-population statistics.
  - Queries are clips with order > 10 whose video is not in the support.
- **Endpoint.** Equal-modality normalised MAE: mean over EEG, ECG, EDA and respiration of each modality's coordinate MAE.
- **Uncertainty.** Participant-cluster bootstrap, 2,000 draws, seed 20261206.
- **Primary comparison.** At k = 5: J1 (full-covariance joint Gaussian EB) and J1R (M18 + (J1 − J0)) against exact M18.
  J0 (diagonal joint EB) is the matched control.
- **GO thresholds.** Clean: J1 or J1R ≥ +0.5%. Masked: four-modality mean ≥ +1.0%.

## 3. Headroom diagnostic (Priority One)

M18 at k = 5 has MAE 1.1218. The breakdown below compares M18 with references; positive means the reference is better.

| Source of remaining error | Measurement | Share of M18 error |
|---|---|---|
| Individual baseline: any constant per session, chosen with oracle access to the queries (not deployable) | ORACLE_CONST 1.0131 | **9.7%** [6.6, 14.8] |
| Trial-to-trial variation (what no session constant can remove) | 1 − 9.7% | **≈ 90%** |
| More calibration (5 → 10 clips) | M18@10 1.1130 | 0.78% [−0.07, +1.63] |
| Personalisation already captured (POP → M18@5) | POP 1.1698 | 4.3% [2.2, 6.4] (relative to M18@5) |
| Cross-modal dependence | Σ_b shrinkage λ_b = 1.0 in all 12 fits; Gaussian theory full/diagonal MSE ratio 0.98–0.99 at n = 5 | ≤ 1–2% even in theory; 0 in practice |
| Corruption | 2.6–3.8% of support values lie beyond 4 robust SD | Small; M18's robust rules already apply |
| Stimulus information beyond M18's video term (Amendment 2, V_B) | adding the video residual makes it **worse**: −3.2% [−4.3, −2.3] | **None deployable** (frozen reading: `no_deployable_stimulus_headroom_1pct`; V_A agrees, −4.2%) |

**Stationarity of support and query.** Level coordinates transfer strongly; most change coordinates transfer weakly.
Correlation between the support mean and the query median, range over outer folds:
- Levels: EEG relative power 0.85–0.97, rr_mad ≈ 0.92, resp_log_amplitude ≈ 0.97.
- Weak change coordinates: clean_2_2_change ≈ 0, heart_rate_change 0.01–0.54, resp_late_amp_ratio 0.24–0.46.
- EDA in between: eda_rise 0.17–0.64, eda_late_change 0.50–0.85.

Where the session mean transfers weakly, no session offset can help much. Per-coordinate headroom was not computed, so
this is a qualitative reading.

**Go/no-go reading.**
- Even a perfect, oracle session constant would remove under 10% of M18's error.
- Measured from POP, the oracle gap is about 13.4% of POP's error. M18 at 5 clips closes about 31% of that gap, so
  session-level room remains in principle.
- The two candidates designed to take it (cross-modal covariance and stimulus residuals) did not.
- Most of M18's error (≈ 90%) is within-session trial variation, which no session-level correction can remove.

A larger model was not justified by this evidence, and none was trained.

## 4. Matched results against M18 (k = 5, clean, 96 entries, 32 participants)

| Arm | MAE | Gain vs M18@5 | 95% CI |
|---|---|---|---|
| M18@5 (incumbent) | 1.1218 | — | — |
| J0@5 (diagonal control) | 1.1246 | −0.26% | [−0.87, +0.34] |
| J1@5 (full covariance) | 1.1251 | −0.30% | [−1.03, +0.40] |
| J1R@5 (M18 + cross-modal delta) | 1.1228 | −0.09% | [−0.36, +0.13] |

Both candidates fail GO. The 5% aspiration lies outside every interval. There was no mounted or real-data run
against an organizer scorer (see §7).

## 5. Per-modality results, masked regime, budgets and negative controls

**Per-modality MAE at k = 5:**

| Arm | EEG | ECG | EDA | Respiration |
|---|---|---|---|---|
| M18 | 0.6868 | 1.2004 | 1.9972 | 0.8546 |
| J0 | 0.6853 | 1.2048 | 2.0115 | 0.8527 |
| J1 | 0.6853 | 1.2067 | 2.0112 | 0.8531 |
| J1R | 0.6870 | 1.2019 | 2.0003 | 0.8550 |

- **Masked modality (does information cross modalities?).** One modality's support is hidden and predicted from the
  others. All arms are identical to M18, with a gain of exactly 0 in every modality. This follows mechanically from
  λ_b = 1.0: with 16 training sessions per fit, the shrinkage estimator keeps no off-diagonal between-session
  covariance. The zero is therefore a property of this estimator at this sample size, not a direct test showing that
  no cross-modal information exists.
  - Σ_w kept off-diagonal terms (λ_w 0.43–0.79). They changed the clean forecasts slightly but cannot fill in a hidden
    modality.
  - Masked entries are EEG 96/32, ECG 93/31, EDA 75/25 and respiration 96/32 (entries / participants); a modality is
    scored only where its support exists.
- **Lower budgets (exploratory, not prespecified as primary, no CI).** Point estimates from the saved means:
  - At k = 1, M18 (1.1794) is worse than no calibration at all (POP 1.1698, about 0.8% worse).
  - J0@1 1.1675 and J1@1 1.1685 are about 1% better than M18@1, mostly by avoiding that harm.
  - At k = 3, J0 and J1 are 0.3% better than M18@3.

  This suggests a possible guard: M18 should fall back to POP at k = 1. It is a hypothesis for a separate freeze, not
  a result.
- **Negative controls.** The permuted-Σ_b and donor-support controls were frozen as Phase B outputs. Phase B was
  refused, so they **were not run**. Expectation, not measured: with λ_b = 1, permuting Σ_b would change little. The
  Σ_w channel is not covered by that permutation (Amendment 1).
- **Deviation from the freeze.** The freeze asks for a query-key SHA-256. Phase A recorded none: only Phase B computes
  it. Query parity holds by construction, because every arm is scored on the same session records in the same loop,
  but no hash was recorded.

## 6. Compute and runtime

- CPU only, one thread (`threadpool_limits(1)`). Python 3.12.1, numpy 2.4.6, pandas 3.0.1, scikit-learn 1.9.1
  (clean-env).
- Phase A took 227.9 s in total, of which 190.5 s were Population fits.
- The video diagnostic took 272.2 s.
- The tests took about 60 s.
- No GPU, no cloud and no dispatch.

## 7. Accepted scorer and receipt

**None for OMEGA.** No mounted run happened:

- **Credential.** The team credential is known to be exposed. Dispatch stays blocked until the owner and organizer
  resolve the risk.
- **E31C.** `score_e31c/4` (sha256 `1952b842…bc026`) has acceptance V4 at `42708e0`: GO_WITH_FIXES with 3 MINOR
  gaps. The owner decision is pending (accept at `/4`, or require `/5`).
  - E31C answers a robustness question, not clean accuracy.
  - Given this NO-GO, closing it is **not** a priority for predictive improvement.
- **E32A.** Its fitting engine is frozen, but it has no mounted runner, no strict scorer and no measured outcome. It
  is **not** an empirical advance.

## 8. Strongest measured finding

The headroom decomposition itself:

- About 90% of M18's equal-modality error is within-session trial variation.
- An oracle session constant reaches only 9.7%.
- Calibration beyond 5 clips adds 0.8% (CI includes 0).
- Joint cross-modal covariance cannot be estimated from 16 sessions (λ_b = 1.0 everywhere).
- Stimulus residuals beyond M18's own video term hurt, by −3.2% [−4.3, −2.3].

For pre-video forecasting, **neither cross-modal covariance nor stimulus residuals improve on M18 on this cohort**,
and most of the remaining error is trial-level. Further gains would need either a better session-level estimator than
the two tested, or trial-level information that is legitimately available before the clip. None is identified here.

## 9. What failed, and why

1. **J1 full covariance.** Shrinkage drove Σ_b to diagonal. Only Σ_w kept off-diagonal terms, so J1 ≈ J0. Only 16
   sessions per fit, with 10 coordinates in 4 blocks, is too few.
2. **J1R.** With no cross-modal delta to add, it collapses to M18 (−0.09%).
3. **Phase A H_video.** It was biased toward 0 by a cross-frame residual mismatch (Amendment 1, MAJOR 2), and
   Amendment 2 replaced it. The corrected diagnostic still shows no headroom.
4. **The 5% target** was not reached: every candidate's interval stays below +0.4%.
5. **Competitors.**
   - Team 12's EEGPT/JEPA decodes from signals recorded during the clip. That information is unavailable pre-video,
     and their objective differs.
   - Team 19 (validity before personalisation) and Team 32 (the stimulus dominates the population signal) are
     consistent with this result.
   - NOESIS-Trace and NEUROQUEST were **not located publicly**, so no method from them was implemented or tested.
     Crowd-conditioned traces would also break the contract if the crowd measures do not exist at forecast time.

## 10. Reusable predictor interface (PhysioTrust Intelligent Experiment Designer)

`predictor.py` (sha256 `8454e47a…`, tested by `test_predictor.py`, 3 tests OK) provides:

- **`ForecastPredictor` protocol:** `fit(frame)`, `predict(request)`, `information_contract()` and
  `calibration_value()`.
- **`M18Predictor`:** a thin adapter over `physiotrust.engine.Engine`. It adds no model. Its predictions are
  JSON-identical to the Engine's on the synthetic demonstration cohort.
- **`INFORMATION_CONTRACT`:** states what the designer may and may never feed a forecaster: no future clips, no
  test-population normalisation, no absent crowd data, no eye streams.
- **`calibration_value()`:** the Phase A budget curve, the oracle floor and the 5 → 10 gain, labelled exploratory
  because it comes from exposed cohort 2. The designer can use it to price one more calibration clip. It is not a
  guarantee.

Any future challenger can implement the same protocol and be compared like for like.

## Preserved

M18 is the incumbent. Nothing outside `omega_predict/` changed.

The following are untouched: stable `main`, `process.py`, the eligible submission, historical scorers and hashes, the
C1 reserve, masked organizer targets, eye streams, and other challengers' branches.

Only aggregates are committed. There are no per-query or participant-level outputs.
