# FREEZE OMEGA-P1: predictive headroom of M18 and joint (cross-modal) empirical-Bayes personalisation

Frozen 2026-12-06, before any OMEGA-P1 number exists. Code: `joint_eb.py` (estimator), `run_omega.py` (pipeline).
Post-deadline research (release B). Local only: no organiser mount, no dispatch, no credential use.

## 1. Questions

1. **Headroom (Phase A, training-only).** How much of M18's error at budget 5 could any per-session correction
   remove, and which source dominates what is left: unestimated individual baseline, cross-modal dependence,
   too few calibration clips, measurement corruption, trial-to-trial variation, or stimulus information?
2. **Joint personalisation (Phase B, only on GO).** Does a multivariate empirical-Bayes correction that borrows
   across modalities beat exact M18?

## 2. Population and information contract

- **Data:** the team's local cohort-2 Day-2 cache used by E1/E2 (`c2_day2_mounted_cache.pkl`, SHA-256
  `18166371…0c18`): 32 participants, one session each, 1,656 clips. Eye columns are dropped before anything is fitted
  (`engine.strip_eye`). No cohort-1 code, no masked organiser target, no eye stream, no raw signal.
- **Role:** an **exposed development cohort**. Every OMEGA-P1 number is exploratory development evidence, not a held
  test and not a HABS-mount result.
- **Sessions and queries:** `session_models.sessions` (Day 2): support = exposure-1 clips with order ≤ 10;
  queries = later exposure-1 clips (order > 10) whose video is not in the support, starting after the last support
  clip, with at least one observed target. This is the E1/E2 and E19 query rule.
- **Forecast-time information:** the M18 population baseline (stimulus context including video identity, fitted on
  training participants), the session's rest features (M13 prior), and the residuals of the session's support clips
  with order ≤ k. Never: query targets, query-window quality, later clips, held-participant statistics, or
  test-population normalisation. Oracle quantities in Phase A use query targets and are **diagnostics only, never
  deployable**.
- **Units:** M18 normalised residuals (training-population scale).

## 3. Folds

Outer: `session_models.folds(frame, 4, "session-outer", seed)` (identical to E1). Inner (Phase A and Σ estimation):
`session_models.folds(train, 3, "omega-inner", seed)` on the outer training participants only. Each inner fold is
residualised by an M18 `engine.Population` fitted on the other two inner folds. Participants are disjoint at both
levels.

## 4. Endpoint

Per session: absolute error of each query coordinate, averaged per coordinate over the queries where it is observed,
then within modality (EEG, ECG, EDA, Respiration), then across modalities with at least one scored coordinate
(**equal-modality**, as E19 and E30C). Population value: mean over sessions (one per participant). Relative gain of
arm A over M18 = (M18 − A) / M18 on population means.

Uncertainty: participant bootstrap of the per-session paired differences, 2,000 draws, seed 20261206 (conditional
on the fitted models; nothing refitted).

## 5. Arms

| Arm | Rule |
|---|---|
| POP | M13 rest prior only |
| M18 | exact `robust_rest_eb.apply_eb` with the fold's fitted rules (the incumbent) |
| J0 (matched diagonal control) | Gaussian EB, prior mean = rest prior, diagonal Σ_b and Σ_w |
| **J1 (candidate 1)** | Gaussian EB with the full shrunk Σ_b and Σ_w (clip-level likelihood, missing values skipped) |
| **J1R (candidate 2)** | M18 + (J1 − J0): M18's robust per-coordinate estimate plus the cross-modal increment only |

Σ estimation (training sessions only, `joint_eb.estimate`):

- Σ_b, the covariance of the transferable session offset, is the symmetrised **cross-moment** of the session's
  support mean and query mean, both centred at the rest prior. Independent noise and drift between early and late
  clips do not bias it. Pairwise-complete sessions.
- Σ_w is the pooled within-session covariance of support clips about their session mean, using pairwise-complete
  clips.
- Both are projected to the nearest positive semidefinite matrix. Their correlations are then shrunk toward 0 with
  the Schäfer–Strimmer intensity λ* (computed from the same products). A ridge of 1e-4 × the mean diagonal is added
  before inversion.

The posterior mean is θ = A⁻¹ b, where A = Σ_b⁻¹ + Σ_t P_tᵀ Σ_w,OO⁻¹ P_t and b = Σ_b⁻¹ μ0 + Σ_t P_tᵀ Σ_w,OO⁻¹ r_t,O,
over support clips t ≤ k with observed coordinates O.

## 6. Phase A: training-only diagnostic (per outer fold, on inner cross-fits only; held fold untouched)

For every outer-training session (inner-fold residuals; Σ for J0/J1/J1R from the *other* inner folds):

| Quantity | Meaning |
|---|---|
| M18(k), k ∈ {0, 1, 3, 5, 10} | incumbent and the calibration-budget curve |
| ORACLE_CONST | per session and coordinate, the median of that session's query residuals (exact minimiser of the endpoint over constant corrections; **not deployable**) |
| ORACLE_VIDEO_CONST | ORACLE_CONST after subtracting a training-population video effect (below) |
| M18V | M18(5) + shrunk per-video median residual of other inner folds' sessions (stimulus lever) |
| J0, J1, J1R at k ∈ {1, 3, 5} | candidates and control |
| masked-modality regime | for each modality, its support values removed: M18, J0, J1, J1R on that modality's coordinates |
| corruption share | share of support values farther than 4 robust SD (1.4826 × MAD) from the session median |
| support–query stationarity | per coordinate, correlation across sessions of the support mean (k = 10) and the query median |
| Gaussian theory | predicted offset-MSE ratio of full versus diagonal posterior at n = 5 under the estimated Σ |

Video effect: for each video, the median residual over other inner folds' clips of that video (support and queries),
shrunk by n / (n + 5). It is computed from training participants only.

Headroom fractions (pooled population means over all outer folds' training sessions):
H_const = (M18(5) − ORACLE_CONST) / M18(5); H_budget = (M18(5) − M18(10)) / M18(5);
H_video = (M18(5) − M18V) / M18(5).

## 7. GO / NO-GO (frozen)

Phase B is run for a candidate in a regime only if Phase A shows, pooled over outer folds:

- **clean regime:** the candidate's relative gain over M18 at k = 5 ≥ **+0.5%**;
- **masked-modality regime:** the candidate's mean relative gain over masked M18 on the masked coordinates,
  averaged over the four modalities, ≥ **+1.0%**.

If no candidate passes in any regime: **NO-GO**. Phase B is not run, and M18 stays the incumbent. A NO-GO is a
valid result. No arm, shrinkage rule, threshold or Σ estimator is changed after Phase A numbers are seen.

## 8. Phase B: labels (only on GO; one run)

Arms are fitted on the outer training participants: M18 = `engine.Population(train)`, and Σ comes from the inner
cross-fit residuals. They are evaluated once on the held outer fold.

| Label | Condition (candidate vs M18, k = 5, regime that passed GO) |
|---|---|
| `dev_gain_meaningful` | relative gain ≥ 1.0% and the 95% lower bound of the mean difference > 0 |
| `dev_gain_excluded` | 95% upper bound of the relative gain < 1.0% |
| `dev_gain_inconclusive` | otherwise |

Also reported: whether the 95% interval reaches the aspirational 5%, per-modality MAE, k = 1 and 3, and two negative
controls:

1. **Permuted Σ_b.** Σ_b is re-estimated after independently permuting session labels within each modality block.
   This destroys cross-modal offset covariance and keeps the marginals. A real cross-modal gain must vanish.
2. **Donor support.** Each session uses another held participant's support (cyclic within the fold). It must be
   worse than POP.

The C2 cohort is exposed, and Phase A training sets jointly cover all 32 participants. So Phase B on C2 is a
development confirmation, not an independent test. An independent test would need the HABS mount: exact-revision
acceptance, a resolved credential and owner/organiser authorisation, none of which is requested here.

## 9. Output

Aggregate JSON only (`OMEGA_P1_RESULTS.json`): population means, intervals, counts, query-key SHA-256, runtimes,
code and cache hashes. No participant code, per-participant value or raw residual is written.
