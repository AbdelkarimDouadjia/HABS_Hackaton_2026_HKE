# FREEZE E31C: ambiguity-aware personal calibration by training-only minimax regret

Frozen 2026-12-06, before any E31C outcome on real recordings exists. Module `physiotrust/e31c_ambiguity.py`,
campaign `physiotrust/campaign_e31c.py`, strict scorer `physiotrust/verify/score_e31c.py` (`score_e31c/1`). Only the
synthetic fixture and synthetic unit tests have been run. **Not dispatched:** dispatch is blocked until the exposed
team key is rotated and organiser permission for December runs is confirmed (see `final/omega/SECURITY_INVENTORY.md`
and `dominion/DOMINION_STATUS.md` on the research branch).

## 1. Question

E30C showed that the right calibration estimator depends on the type and rate of support corruption (descriptive
regret and break-even analysis, `research/arena/challenger_a/dominion/`). Fixed ½ shrinkage had the lowest
descriptive max regret, but it was not selected in advance and its clean cost (0.0042) has no interval.

**Primary question.** At a matched clean cost, does a training-learned convex combination of the prior, the
operational personal estimate and a trimmed personal estimate (MIX_T) reduce worst-condition regret beyond the best
training-tuned shrinkage factor (SHRINK_T)? SHRINK_T is the strongest simple reference: it is the same optimisation
restricted to {POP, PERSONAL}, so the only new ingredient tested is robust trimming. The simple method may win.

## 2. Setting (identical to E19 / E30C)

Eye-free raw extraction of E19 (cohort-1 reserve and masked codes excluded by the mounted exclusion proof; no eye
stream opened); Day-2 held sessions, one per participant per outer fold; `campaign_e6_e7.DayPopulation` (M18,
eye-free); outer folds `study.OUTER_FOLDS` = 4, namespace "session-outer"; support = the session's clips with
order ≤ 5; prior = the M18 rest prior. **Exposed population**: the result is explanatory, not an independent
confirmation, whatever it shows. POP is the population model *with* its rest-conditioned prior (individual rest data),
not a non-personal model.

## 3. Conditions (support residuals only; queries and targets never change)

| Condition | Variants | Intervention |
|---|---|---|
| CLEAN | CLEAN | none (not verified artefact-free: only unperturbed by the experiment) |
| SLOT_SPIKE | ±4 | every observed coordinate of ONE physical support clip: the earliest clip (row in clip order) with any observed coordinate; missing coordinates stay missing |
| SHIFT | ±1 | every support value (coherent offset) |
| SCALE3 | ×3 | every normalised support residual × 3 (not a verified amplifier gain change) |
| COORD_SPIKE (descriptive only) | ±4 | E30C's intervention: the earliest observed value of each coordinate (may be different physical clips) |

Variants of a condition are averaged per session. The primary condition family is **E = {CLEAN, SLOT_SPIKE, SHIFT,
SCALE3}**, fixed now and not expanded after results.

## 4. Arms

Per coordinate, base estimates POP = π, PERSONAL = the M18 rule (parity with `apply_eb` on CLEAN), TRIM1 = the M18
rule after dropping the support value farthest from the support median (n ≥ 3). Arms are convex weights
(w_POP, w_PERSONAL, w_TRIM1) applied to these estimates:

| Arm | Weights | Role |
|---|---|---|
| POP, PERSONAL, TRIM1 | vertices | comparator family A0 (with FIXED_SHRINK) |
| FIXED_SHRINK | (½, ½, 0) | E30C's fixed shrinkage, comparator family A0 |
| SHRINK_T | training-optimal on the edge {POP, PERSONAL} | **strongest simple reference** |
| **MIX_T** | training-optimal on the full simplex (always considers SHRINK_T's solution) | **primary candidate** |
| CLEAN_FIT | training CLEAN risk minimiser on the full simplex, no constraint | negative control |
| SELECTED | the A0 arm with the lowest training max regret among those meeting the clean cap | reported |

**Training objective (inside each outer fold, training participants only).** The training participants are split in
two halves (namespace "e31c-weights"); each half is residualised, and its rules are taken, from a `DayPopulation`
fitted on the other half. On these cross-fitted sessions, with exact cell-level equal-modality risks R̂_e:

minimise over w in the simplex face: max_{e∈E} [R̂_e(w) − min_{a∈A0} R̂_e(a)] + 10⁻⁶ R̂_CLEAN(w),
subject to R̂_CLEAN(w) ≤ R̂_CLEAN(PERSONAL) + 0.0025.

The objective is convex and piecewise linear; it is minimised on a barycentric grid of step 0.01 refined to 0.001 in
a ±0.02 box (deterministic; ties broken by grid order). Held sessions never enter weight fitting. Known mismatch
(as in E30C's τ): weights are fitted under half-sample models and applied under the full-training model.

## 5. Endpoints

Per held session, the E30C equal-modality score (per coordinate mean |error| over finite targets, then per modality,
then across available modalities). R_e(a) = mean over held sessions (participant-balanced).
- **Primary:** Δ = MaxRegret(SHRINK_T) − MaxRegret(MIX_T), MaxRegret(a) = max_{e∈E} [R_e(a) − min_{b∈A0} R_e(b)].
- **Clean safeguard:** R_CLEAN(MIX_T) − R_CLEAN(PERSONAL), noninferiority margin 0.005 (one-sided 95% upper bound).
- **Secondary:** MaxRegret(PERSONAL) − MaxRegret(SHRINK_T); clean cost of SHRINK_T and FIXED_SHRINK (the interval
  missing in E30C); negative control MaxRegret(CLEAN_FIT) − MaxRegret(MIX_T); per-participant oracle regret
  mean_i max_e [R_ie(a) − min_{b∈A0} R_ie(b)] (upper bound under participant-dependent conditions); worst-condition
  MAE; degradation; per-modality MAE and worst modality; fold weights; slot accounting (nominal clips, valid clips,
  physically perturbed slots, affected coordinate-sessions, coordinates unavailable on the slot but observed
  elsewhere, slot-row counts).
- **Inference:** participant bootstrap, 2,000 draws, seed 20261231. In every draw the condition means, the A0
  minimum and both maxima are recomputed, so the choice of worst condition and reference arm is resampled. Percentile
  intervals of a difference of maxima are approximate (non-smooth functional, possible bias at ties); no exact
  finite-sample guarantee is claimed. Conditional on the fitted models and weights.

## 6. Decision rules (frozen; `e31c_ambiguity.labels`, re-derived by the scorer)

Let Δ have point estimate d and 95% interval [lo, hi]; clean_ok = one-sided upper bound of the clean cost ≤ 0.005.
1. If MIX_T puts zero weight on TRIM1 in every fold: `trim_component_not_selected`.
2. Else if lo > 0, clean_ok and d ≥ 0.20 × MaxRegret(SHRINK_T): `mixture_reduces_max_regret`.
3. Else if lo > 0 and clean_ok: `mixture_gain_below_practical_margin`.
4. Else if lo > 0: `mixture_gain_without_clean_safeguard`.
5. Else if hi < 0: `tuned_shrinkage_better`.
6. Else: `max_regret_difference_inconclusive`.
Secondary labels: `mix_clean_noninferior` / `mix_clean_noninferiority_not_shown`;
`tuned_shrinkage_reduces_max_regret_vs_personal` (lower bound > 0) / `tuned_shrinkage_gain_not_shown`;
`fixed_shrink_clean_noninferior` / `fixed_shrink_clean_noninferiority_not_shown`; `clean_fit_worse` (lower bound
> 0) / `clean_fit_not_shown_worse`.

**Predictions (made now, reported whether or not they hold):**
- P1: the SHRINK_T personal weight lies in (0.3, 0.9) in every fold.
- P2: SHRINK_T reduces max regret vs PERSONAL (lower bound > 0).
- P3: SHRINK_T's worst condition is SHIFT or SCALE3.
- P4: the negative control is not better than MIX_T (point estimate ≥ 0).
- P5: MIX_T puts positive weight on TRIM1 in at least half of the folds.
Our honest expectation is that trimming adds little worst-case value because the coherent conditions dominate the
maximum, i.e. label 1, 5 or 6 is at least as likely as label 2.

## 7. Stopping and governance

- One execution. No re-run, re-weighting, new condition or new margin after any E31C outcome is seen.
- Fewer than 30 held sessions: `insufficient_sessions` for every label, no scientific decision.
- The receipt holds aggregates only (no per-session or per-query value, no participant identifier).
- Dispatch requires: rotation of the exposed team key or an organiser-approved safe procedure, organiser permission
  for December runs, independent acceptance of this exact revision, an empty organiser queue, one dispatch owner,
  and restoration of main to tree `031bd2a7…`, `process.py` blob `99297dc0…`.
