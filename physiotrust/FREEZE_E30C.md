# FREEZE E30C: reference-stability gate on real held sessions

Frozen 2026-12-06, before any E30C outcome on real recordings exists. Module `physiotrust/e30c_reference.py`,
certificate `physiotrust/reference_stability.py`, campaign `physiotrust/campaign_e30c.py`, strict scorer
`physiotrust/verify/score_e30c.py` (`score_e30c/1`). Only the synthetic fixture has been run.

## 1. Question

The personal reference correction of M18 is estimated from K = 5 support clips. If one support clip is corrupted,
how much does the physiological prediction degrade, and does a gate built on the exact deletion envelope
(`reference_stability.envelope`, theorem in its docstring) reduce that harm **without losing clean accuracy**?

This is a controlled synthetic intervention on real observations: real support residuals are perturbed in
predefined ways. The query clips and their targets are never changed. No raw signal or residual leaves the mount.

## 2. Setting (identical to E19)

- Population: eye-free raw extraction of E19 (cohort-1 reserve and masked codes excluded by the E19 mounted
  exclusion proof; no eye stream is opened). Day-2 held sessions, one per participant per fold.
- Model: `campaign_e6_e7.DayPopulation` (M18, eye-free), outer participant folds `study.OUTER_FOLDS` = 4,
  namespace "session-outer". Support: the session's clips with order ≤ 5. Prior: the M18 rest prior.
- Units: residuals normalised by the training population scale (as in M18).

## 3. Perturbations of the support residuals (frozen)

| Name | Intervention |
|---|---|
| CLEAN | none |
| SPIKE_POS / SPIKE_NEG | +4 / −4 on one clip: for each coordinate, the earliest support clip observed on it |
| SHIFT_POS / SHIFT_NEG | +1 / −1 on every support value (coherent shift; a unit or session offset) |
| SCALE3 | every support value × 3 (gain change) |

SPIKE and SHIFT are reported pooled over sign (per-session mean of the two signs).

## 4. Arms (all receive the same support values, prior and rules)

| Arm | Rule |
|---|---|
| POP | prior only |
| PERSONAL | the M18 per-coordinate EB rule (zero / normal / huber / laplace); must equal `apply_eb` on CLEAN |
| FIXED_SHRINK | prior + 0.5 (PERSONAL − prior) |
| MEDIAN | the M18 rule applied to n copies of the support median |
| TRIM1 | the M18 rule after dropping the support value farthest from the support median (n ≥ 3) |
| **GATE_TRIM (primary candidate)** | PERSONAL, unless the b = 1 deletion-envelope width exceeds τ_j; then TRIM1 |
| GATE_SHRINK (secondary candidate) | PERSONAL, unless width > τ_j; then the envelope point closest to the prior |

τ_j = 0.95 quantile of CLEAN b = 1 envelope widths over cross-fitted **training** Day-2 sessions of the outer fold
(two halves; each half is residualised by a `DayPopulation` fitted on the other half; the main fold's rules are
used). Only support values enter τ_j: no query target, no held-fold data. Coordinates with the `zero` rule never
flag. Strongest robust comparator: the arm among FIXED_SHRINK, MEDIAN, TRIM1 with the lowest MAE on the same
perturbation pool, chosen after the fact (this favours the comparator and makes the candidate's test harder).

## 5. Endpoint

Per held session: absolute error of each query coordinate, averaged per coordinate, then within each modality
(EEG, ECG, EDA, Respiration), then across available modalities (equal-modality). One session per participant, so
the population mean over sessions is participant-balanced. Also reported: pooled coordinate MAE, per-modality MAE,
worst modality, degradation (perturbed − CLEAN), flag rates, usable support, sessions and queries evaluated,
query-key SHA-256, and the PERSONAL/`apply_eb` parity on CLEAN.

**Key parity with E19.** The E19 mount receipt records 109 sessions, 4,195 queries and query-key SHA-256
`85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c` (same key format, same Day-2 sessions and query
filter). The scorer reports whether E30C reproduces it. A mismatch is disclosed with the result, not blocking: it
would mean the mount or the environment changed, and the E30C population would then not be the E19 population.

Uncertainty: participant bootstrap, 1,000 draws, seed 20261230, conditional on the fitted models (nothing refitted).
No crossed video bootstrap: each session's queries are averaged first. Margin 0.005 (equal-modality normalised MAE).

## 6. Frozen labels

Contrasts are "worse arm − better arm" in MAE (positive = the candidate is better).

| Label | Condition |
|---|---|
| `gate_reduces_spike_harm` | SPIKE: PERSONAL − GATE_TRIM mean ≥ 0.005 and lower bound > 0, **and** CLEAN safeguard holds |
| `gate_spike_gain_without_clean_safeguard` | SPIKE gain as above, CLEAN safeguard fails |
| `gate_spike_gain_excluded` | SPIKE upper bound < 0.005 |
| `gate_spike_inconclusive` | otherwise |
| CLEAN safeguard `gate_clean_noninferior` | CLEAN: lower bound of PERSONAL − GATE_TRIM > −0.005; otherwise `gate_clean_noninferiority_not_shown` |
| Robust (SPIKE and CLEAN separately) | lower bound of BESTROBUST − GATE_TRIM > 0: `gate_beats_strongest_robust`; > −0.005: `gate_noninferior_to_strongest_robust`; else `gate_noninferiority_to_robust_not_shown` |
| Structural | `insufficient_sessions` if fewer than 30 sessions are evaluated |

## 7. Frozen falsification predictions (reported as met / not met)

| ID | Prediction |
|---|---|
| F1 | SPIKE flag rate (coordinate-sessions, pooled over sign) ≥ 0.5: the gate sees a single corrupted clip |
| F2 | CLEAN flag rate ≤ 0.10: the gate rarely fires on clean support |
| F3 | SHIFT flag rate ≤ CLEAN flag rate + 0.02: a coherent shift is **not** detected (predicted blindness) |
| F4 | SHIFT: abs(PERSONAL − GATE_TRIM) ≤ 0.005: the gate does not repair a coherent shift |
| F5 | CLEAN (descriptive): flagged sessions have a larger PERSONAL − POP excess error than unflagged ones |

## 8. Limits

- The perturbations are synthetic; real corruptions may differ in size, sign, and how many clips they touch.
- The envelope bounds deletions, not replacements; it does not identify the true reference; it cannot see coherent
  shifts (F3 tests that this limit holds in data).
- Exposed population (the E19 population): explanatory, not independent confirmation. CPU only; no CUDA claim.
- The receipt holds aggregates only.
